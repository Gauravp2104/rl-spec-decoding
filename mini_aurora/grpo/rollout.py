"""GRPO serving: stochastic draft-tree sampling with behavior log-probs, one lossless verify pass, per-path rewards.

A round (bs = 1, greedy verification, target KV cache):

1. ``sample_paths``: the served draft (behavior policy μ = q_{θ_v}) samples G independent chains of depth K after
   x_n, at ``temperature``. Step 0 is shared; its distribution is sampled G times with replacement, then each chain
   is unrolled on its own (the same backbone calls as ``Drafter.propose``). The log-prob of every sampled token
   under μ is kept: the trainer's importance weights need it.
2. ``merge_paths``: the G chains (plus, with ``union``, every node of the deterministic baseline tree from
   ``Drafter.propose_tree``) become one prefix tree; identical prefixes share a node.
3. The target verifies the tree in one pass (BP-05's tree mask / positions / cache crop). ``walk_greedy`` picks the
   committed path, so the output is token-for-token target greedy decoding whatever the tree holds.
4. ``path_accepted``: sampled path j's accepted length L_j, read from the same target argmaxes (each node's
   argmax depends only on its ancestors under the tree mask, so the extra union nodes don't change L_j).

With ``union`` the served τ̄ is at least the baseline tree's (the committed path is the best in the tree), so
exploration costs verify width, not acceptance. Without it the served tree is only the G samples.

Each request yields a ``GRPOTrace``: BP-06's training sample (prompt + completion, aux / final-norm states, loss
mask; Aurora's forward-KL anchor uses it) plus, per round, the context position, the G sampled chains, their
behavior log-probs, their accepted lengths and the draft version that sampled them.
"""

import time
from dataclasses import dataclass, field

import torch
from transformers import DynamicCache

from mini_aurora.models.target import _sync
from mini_aurora.server.drafter import Drafter
from mini_aurora.server.reference import eos_token_ids
from mini_aurora.server.spec_decode import SpecOutput, _training_sample
from mini_aurora.server.target_step import target_forward
from mini_aurora.server.tree import DraftTree, cache_keep, tree_attention_mask, tree_position_ids, walk_greedy

from aurora.models.target.eagle3_target_model import Eagle3TargetOutput, HFTargetModel  # noqa: I001


@dataclass
class SampledPaths:
    draft_ids: torch.Tensor  # (G, K) draft-vocab IDs
    tokens: torch.Tensor  # (G, K) the same as target IDs
    logp: torch.Tensor  # (G, K) log μ(a_i | s_i) at the sampling temperature


@dataclass
class GRPOTrace:
    """One served request, as the GRPO trainer consumes it (moved to CPU by ``SamplePool.put``)."""

    sample: Eagle3TargetOutput  # BP-06 sample: input_ids (1, N), hidden_states (1, N, 3h), last_hidden_states, loss_mask
    last_token: torch.Tensor  # 0-d: the final generated token, so shifted ids = input_ids[1:] + [last_token]
    positions: torch.Tensor  # (R,) context position p = n - 1 the round drafted from
    actions: torch.Tensor  # (R, G, K) sampled draft-vocab IDs
    behavior_logp: torch.Tensor  # (R, G, K)
    accepted: torch.Tensor  # (R, G) accepted length of each sampled path
    versions: torch.Tensor  # (R,) served draft version per round
    temperature: float = 1.0
    request_id: str = ""

    @property
    def version(self) -> int:
        """Oldest draft version in the trace (staleness is measured against it)."""
        return int(self.versions.min()) if self.versions.numel() else -1

    @property
    def rounds(self) -> int:
        return int(self.positions.numel())


@dataclass
class GRPOOutput(SpecOutput):
    trace: GRPOTrace | None = None
    path_accepted: list[float] = field(default_factory=list)  # mean accepted length of the G samples, per round
    tree_nodes: list[int] = field(default_factory=list)  # verified nodes per round


def _draft_setup(draft, input_ids: torch.Tensor, aux_hidden: torch.Tensor, next_token: torch.Tensor):
    dtype = next(draft.fc.parameters()).dtype
    n = input_ids.shape[1]
    hidden = draft.project_hidden_states(aux_hidden.to(dtype))
    position_ids = torch.arange(n, device=input_ids.device).unsqueeze(0)
    mask = draft.prepare_decoder_attention_mask(
        attention_mask=torch.ones_like(input_ids), hidden_states=hidden, batch_size=1, seq_length=n,
        past_key_values_length=0,
    )
    ids = torch.cat([input_ids[:, 1:], next_token.view(1, 1)], dim=1)
    return dtype, hidden, position_ids, mask, ids


@torch.no_grad()
def sample_paths(
    drafter: Drafter,
    input_ids: torch.Tensor,
    aux_hidden: torch.Tensor,
    next_token: torch.Tensor | int,
    k: int,
    group: int,
    temperature: float = 1.0,
    generator: torch.Generator | None = None,
) -> SampledPaths:
    """G chains of depth ``k`` sampled from the draft at ``temperature`` (behavior policy), with their log-probs."""
    draft = drafter.draft
    if aux_hidden.shape[1] != input_ids.shape[1]:
        raise ValueError(f"aux_hidden covers {aux_hidden.shape[1]} tokens, input_ids {input_ids.shape[1]}")
    next_token = torch.as_tensor(next_token, device=input_ids.device)
    dtype, hidden, position_ids, mask, ids = _draft_setup(draft, input_ids, aux_hidden, next_token)
    cache_keys = cache_values = None
    draft_ids, logps = [], []
    for step in range(k):
        b = ids.shape[0]
        embeds = draft.embed_input_ids(ids.clamp(0, draft.target_vocab_size - 1)).to(dtype)
        hidden, cache_keys, cache_values = draft.backbone(
            input_embeds=embeds, hidden_states=hidden, attention_mask=mask.expand(b, -1, -1, -1),
            position_ids=position_ids.expand(b, -1), cache_keys=cache_keys, cache_values=cache_values, use_cache=True,
        )
        logq = torch.log_softmax(draft.compute_logits(hidden[:, -1]).float() / temperature, dim=-1)  # (b, V)
        if step == 0:  # one shared state: draw G first tokens, then fan out into G branches
            choice = torch.multinomial(logq.exp(), group, replacement=True, generator=generator)[0]  # (G,)
            logp = logq[0, choice]
            rows = torch.zeros(group, dtype=torch.long, device=ids.device)
            hidden, ids = hidden[rows], ids[rows]
            cache_keys, cache_values = cache_keys[rows], cache_values[rows]
        else:
            choice = torch.multinomial(logq.exp(), 1, generator=generator)[:, 0]
            logp = logq.gather(1, choice[:, None])[:, 0]
        draft_ids.append(choice)
        logps.append(logp)
        ids = torch.cat([ids[:, 1:], drafter.to_target_ids(choice).view(-1, 1)], dim=1)
    draft_ids = torch.stack(draft_ids, dim=1)
    return SampledPaths(draft_ids, drafter.to_target_ids(draft_ids), torch.stack(logps, dim=1))


def tree_prefixes(tree: DraftTree) -> list[tuple[int, ...]]:
    """Every node's root-to-node path of draft IDs (breadth-first, so parents come first)."""
    prefixes: list[tuple[int, ...]] = []
    for j in range(tree.size):
        parent = int(tree.parent[j])
        head = prefixes[parent - 1] if parent > 0 else ()
        prefixes.append((*head, int(tree.draft_ids[j])))
    return prefixes


def merge_paths(
    paths: torch.Tensor, d2t: torch.Tensor, extra: list[tuple[int, ...]] | None = None
) -> tuple[DraftTree, torch.Tensor]:
    """Prefix tree over ``paths`` (G, K) draft IDs plus the ``extra`` prefixes; returns ``(tree, path_nodes)``.

    ``path_nodes`` (G, K) is the node index (0-based, i.e. verify index - 1) of each path's token at each depth.
    Nodes are breadth-first; ``score`` is unused by verification and left at 0.
    """
    g, k = paths.shape
    rows = [tuple(int(x) for x in row) for row in paths.tolist()]
    prefixes = {row[:d] for row in rows for d in range(1, k + 1)}
    prefixes.update(p for p in (extra or []) if p)
    order = sorted(prefixes, key=lambda p: (len(p), p))
    index = {p: j for j, p in enumerate(order)}
    device = paths.device
    draft_ids = torch.tensor([p[-1] for p in order], dtype=torch.long, device=device)
    parent = torch.tensor([index[p[:-1]] + 1 if len(p) > 1 else 0 for p in order], dtype=torch.long, device=device)
    depth = torch.tensor([len(p) for p in order], dtype=torch.long, device=device)
    tokens = draft_ids + d2t.to(device)[draft_ids]
    tree = DraftTree(tokens, draft_ids, parent, depth, torch.zeros(len(order), device=device))
    path_nodes = torch.tensor([[index[row[:d]] for d in range(1, k + 1)] for row in rows], dtype=torch.long, device=device)
    return tree, path_nodes


def path_accepted(choice: torch.Tensor, tree: DraftTree, path_nodes: torch.Tensor) -> torch.Tensor:
    """(G,) accepted length per path: leading nodes whose token is the target's argmax at their parent.

    ``choice`` (T + 1,) is the target's argmax at every verify position (row 0 = the root x_n).
    """
    hit = tree.tokens[path_nodes] == choice[tree.parent[path_nodes]]
    return hit.long().cumprod(dim=1).sum(dim=1)


@torch.no_grad()
def grpo_generate(
    target: HFTargetModel,
    drafter: Drafter,
    input_ids: torch.Tensor,
    max_new_tokens: int = 128,
    k: int = 6,
    group: int = 8,
    temperature: float = 1.0,
    union: tuple[int, int] | None = (3, 8),
    generator: torch.Generator | None = None,
    request_id: str = "",
) -> GRPOOutput:
    """Serve ``input_ids`` (1, n) with sampled-path trees; greedy output equals ``reference_generate``.

    ``union = (top-k, beam)`` adds the deterministic tree of that shape (depth ``k``) to every round; None serves
    the G samples alone.
    """
    eos = eos_token_ids(target)
    d2t = drafter.draft.d2t
    device = input_ids.device
    start = time.perf_counter()

    step = target_forward(target, input_ids, DynamicCache(), num_logits=1)
    context, aux, last, cache = input_ids, step.aux_hidden, step.last_hidden, step.past_key_values
    next_token = step.logits[0, -1].argmax()
    out, accepted, versions = [int(next_token)], [], []
    positions, actions, logps, path_acc, nodes = [], [], [], [], []

    while len(out) < max_new_tokens and out[-1] not in eos:
        sampled = sample_paths(drafter, context, aux, next_token, k, group, temperature, generator)
        extra = None
        if union is not None:
            extra = tree_prefixes(drafter.propose_tree(context, aux, next_token, k=k, topk=union[0], beam=union[1]))
        tree, path_nodes = merge_paths(sampled.draft_ids, d2t, extra)

        verify_ids = torch.cat([next_token.view(1, 1), tree.tokens.view(1, -1)], dim=1)
        n, size = context.shape[1], verify_ids.shape[1]
        mask = tree_attention_mask(tree.parent, n, target.model.dtype)
        step = target_forward(target, verify_ids, cache, attention_mask=mask,
                              position_ids=tree_position_ids(tree.depth, n))
        logits = step.logits[0, -size:]
        verdict = walk_greedy(logits, tree)
        acc = path_accepted(logits.argmax(-1), tree, path_nodes)

        positions.append(n - 1)
        actions.append(sampled.draft_ids)
        logps.append(sampled.logp)
        path_acc.append(acc)
        nodes.append(tree.size)

        keep = torch.tensor(verdict.keep, device=device)
        context = torch.cat([context, verify_ids[:, keep]], dim=1)
        aux = torch.cat([aux, step.aux_hidden[:, -size:][:, keep]], dim=1)
        last = torch.cat([last, step.last_hidden[:, -size:][:, keep]], dim=1)
        cache = step.past_key_values
        cache_keep(cache, n, verdict.keep)
        next_token = verdict.tokens[-1]
        accepted.append(verdict.accepted)
        versions.append(drafter.version)
        for token in verdict.tokens.tolist():
            out.append(token)
            if token in eos or len(out) == max_new_tokens:
                break

    _sync(device)
    new_ids = torch.tensor(out, device=device)
    seconds = time.perf_counter() - start
    sample = _training_sample(input_ids, new_ids, aux, last)
    long = lambda x: torch.tensor(x, dtype=torch.long, device=device)  # noqa: E731
    trace = GRPOTrace(
        sample=sample,
        last_token=new_ids[-1],
        positions=long(positions),
        actions=torch.stack(actions) if actions else torch.zeros(0, group, k, dtype=torch.long, device=device),
        behavior_logp=torch.stack(logps) if logps else torch.zeros(0, group, k, device=device),
        accepted=torch.stack(path_acc) if path_acc else torch.zeros(0, group, dtype=torch.long, device=device),
        versions=long(versions),
        temperature=temperature,
        request_id=request_id,
    )
    return GRPOOutput(input_ids, new_ids, seconds, accepted, versions, k, sample, trace=trace,
                      path_accepted=[float(a.float().mean()) for a in path_acc], tree_nodes=nodes)
