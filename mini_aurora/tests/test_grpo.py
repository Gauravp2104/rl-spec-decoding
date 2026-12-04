"""Phase 2 GRPO: reward / advantages / masks, tree merge and per-path acceptance, the loss, the staleness filter
(no model), then with the Qwen3-0.6B target: lossless sampled-tree serving, trainer log-probs equal to the behavior
log-probs, a GRPO step, and a short sync loop.
"""

import pytest
import torch
from huggingface_hub import try_to_load_from_cache

from mini_aurora.grpo.loss import LossConfig, grpo_token_terms, keep_fresh, path_objective, path_weights
from mini_aurora.grpo.reward import RewardConfig, group_advantages, token_mask
from mini_aurora.grpo.rollout import merge_paths, path_accepted, tree_prefixes
from mini_aurora.models.target import DEFAULT_TARGET
from mini_aurora.server.tree import walk_greedy


def test_reward_eq1():
    acc = torch.tensor([[0, 2, 4]])
    assert torch.equal(RewardConfig()(acc, 4), acc.float())
    r = RewardConfig(lam=1.0, kappa=0.5, eta=2.0)(acc, 4)
    assert torch.allclose(r, torch.tensor([[0 - 2.0, 2 - 1.0, 4 + 2.0]]))


def test_group_advantages_and_flat_groups():
    adv, informative = group_advantages(torch.tensor([[1.0, 3.0], [2.0, 2.0]]))
    assert informative.tolist() == [True, False]
    assert torch.allclose(adv[0], torch.tensor([-1.0, 1.0]), atol=1e-4)
    assert torch.equal(adv[1], torch.zeros(2))


def test_token_mask_stops_after_first_rejection():
    m = token_mask(torch.tensor([[0, 2, 3]]), 3)
    assert m[0].tolist() == [[True, False, False], [True, True, True], [True, True, True]]


def test_merge_paths_and_path_accepted():
    d2t = torch.zeros(10, dtype=torch.long)
    paths = torch.tensor([[1, 2], [1, 3], [1, 2], [4, 5]])
    tree, nodes = merge_paths(paths, d2t, extra=[(6,)])
    # nodes: depth 1 = (1,), (4,), (6,); depth 2 = (1,2), (1,3), (4,5)
    assert tree.size == 6 and tree.depth.tolist() == [1, 1, 1, 2, 2, 2]
    assert tree.parent.tolist() == [0, 0, 0, 1, 1, 2]
    assert torch.equal(nodes[0], nodes[2])
    assert tree_prefixes(tree) == [(1,), (4,), (6,), (1, 2), (1, 3), (4, 5)]
    # target argmax per verify position (root, then the 6 nodes): root -> 1, after (1,) -> 3
    choice = torch.tensor([1, 3, 0, 0, 0, 0, 0])
    assert path_accepted(choice, tree, nodes).tolist() == [1, 2, 1, 0]
    logits = torch.nn.functional.one_hot(choice, 10).float()
    assert walk_greedy(logits, tree).accepted == 2  # the committed path is the best path in the tree


def test_grpo_terms_gradient_direction():
    logp = torch.zeros(1, 2, 2, requires_grad=True)
    adv = torch.tensor([[1.0, -1.0]])[..., None]
    terms, stats = grpo_token_terms(logp, logp.detach(), torch.zeros(1, 2, 2), adv, LossConfig())
    obj = path_objective(terms, torch.ones(1, 2, 2, dtype=torch.bool)).sum()
    obj.backward()
    assert (logp.grad[0, 0] > 0).all() and (logp.grad[0, 1] < 0).all()  # raise the better path, lower the worse
    assert torch.equal(stats["is_weight"], torch.ones(1, 2, 2))


def test_importance_weight_truncated():
    cfg = LossConfig(is_cap=2.0)
    logp = torch.zeros(1, 1, 1)
    terms, stats = grpo_token_terms(logp, logp, torch.full((1, 1, 1), -5.0), torch.ones(1, 1, 1), cfg)
    assert stats["is_weight"].item() == 2.0 and stats["truncated"].item() == 1.0
    assert path_weights(torch.tensor([True, False]), 3, cfg).tolist() == [[1.0] * 3, [0.0] * 3]


def test_keep_fresh():
    class T:
        def __init__(self, v):
            self.version = v

    traces = [T(10), T(7), T(4)]
    fresh, deltas = keep_fresh(traces, 10, 3)
    assert deltas == [0, 3, 6] and [t.version for t in fresh] == [10, 7]
    assert len(keep_fresh(traces, 10, None)[0]) == 3


def test_load_stream_skip_continues_after_n(tmp_path):
    import json

    from mini_aurora.grpo.loop import load_stream

    path = tmp_path / "s.jsonl"
    path.write_text("".join(json.dumps({"id": f"r{i}", "domain": "chat" if i % 2 else "code"}) + "\n"
                            for i in range(12)))
    exclude = {"r1", "r4"}
    first = load_stream(path, 4, exclude=exclude)
    rest = load_stream(path, None, exclude=exclude, skip=4)
    assert [r["id"] for r in first] == ["r0", "r2", "r3", "r5"]
    assert [r["id"] for r in rest] == ["r6", "r7", "r8", "r9", "r10", "r11"]  # no overlap, nothing lost
    assert [r["id"] for r in load_stream(path, 2, domain="chat", skip=1)] == ["r3", "r5"]


# --- with the target -------------------------------------------------------------------------------------------

needs_model = pytest.mark.skipif(
    not isinstance(try_to_load_from_cache(DEFAULT_TARGET, "config.json"), str),
    reason=f"{DEFAULT_TARGET} not in the HF cache (run python -m mini_aurora.models.query_target once)",
)


@pytest.fixture(scope="module")
def model():
    from mini_aurora.models.draft import build_draft
    from mini_aurora.models.target import load_target, load_tokenizer
    from mini_aurora.models.vocab import load_vocab_mapping

    target, tokenizer = load_target(dtype=torch.float32), load_tokenizer()
    vocab = load_vocab_mapping()
    torch.manual_seed(0)
    return target, tokenizer, vocab, build_draft(target, vocab, dtype=torch.float32)


def _serve(model, prompt, k=4, group=4, union=(2, 4), max_new_tokens=24, seed=0):
    from mini_aurora.grpo.rollout import grpo_generate
    from mini_aurora.server.drafter import Drafter
    from mini_aurora.server.reference import encode_prompt

    target, tokenizer, _, draft = model
    drafter = Drafter(draft, k=k, version=5)
    ids = encode_prompt(tokenizer, prompt, target.model.device)
    gen = torch.Generator(device=target.model.device).manual_seed(seed)
    return ids, grpo_generate(target, drafter, ids, max_new_tokens, k=k, group=group, union=union, generator=gen)


@needs_model
@pytest.mark.parametrize("union", [(2, 4), None])
def test_grpo_generate_lossless_and_trace(model, union):
    from mini_aurora.server.reference import reference_generate

    ids, out = _serve(model, "Explain what a hash map is in three sentences.", union=union)
    assert torch.equal(out.new_ids, reference_generate(model[0], ids, 24).new_ids)
    tr = out.trace
    r = len(out.accepted)
    assert tr.actions.shape == (r, 4, 4) and tr.behavior_logp.shape == (r, 4, 4) and tr.accepted.shape == (r, 4)
    assert (tr.behavior_logp <= 0).all() and tr.version == 5
    assert all(a >= int(m) for a, m in zip(out.accepted, tr.accepted.max(1).values))
    n = tr.sample.input_ids.shape[1]
    assert n == ids.shape[1] + out.new_ids.numel() - 1 and int(tr.positions.max()) < n


@needs_model
def test_trainer_logprobs_match_behavior(model):
    from mini_aurora.grpo.logprob import trace_logprobs

    _, out = _serve(model, "Write a Python function that reverses a list.", k=5, group=6)
    lp = trace_logprobs(model[3], out.trace, model[0].model.device)
    assert lp.shape == out.trace.behavior_logp.shape
    assert torch.allclose(lp, out.trace.behavior_logp, atol=1e-3)


@needs_model
def test_grpo_step_updates_and_filters(model):
    from mini_aurora.grpo.trainer import GRPOTrainer
    from mini_aurora.online.pool import to_cpu
    from mini_aurora.server.drafter import trainable_state

    target, _, vocab, _ = model
    from mini_aurora.models.draft import build_draft

    torch.manual_seed(0)
    draft = build_draft(target, vocab, dtype=torch.float32)
    traces = [to_cpu(_serve(model, q, seed=i)[1].trace)
              for i, q in enumerate(["What is 17 * 23?", "Name three sorting algorithms."])]
    trainer = GRPOTrainer(target, draft, k=4, batch_size=1, accumulation=2, step=5, beta=0.1, max_staleness=2)
    before = {k: v.clone() for k, v in trainable_state(draft).items()}
    row = trainer.step(samples=traces)
    assert not row["skipped"] and trainer.step_count == 6 and row["step"] == 6
    assert any(not torch.equal(before[k], v) for k, v in trainable_state(draft).items())
    trainer.step_count = 100  # every trace is now 95 versions stale
    row = trainer.step(samples=traces)
    assert row["skipped"] and row["dropped_stale"] == 2 and trainer.step_count == 100


@needs_model
def test_grpo_loop_sync(model, tmp_path):
    from mini_aurora.grpo.loop import GRPOLoop
    from mini_aurora.grpo.trainer import GRPOTrainer
    from mini_aurora.models.draft import build_draft
    from mini_aurora.online.pool import SamplePool
    from mini_aurora.server.drafter import Drafter

    target, tokenizer, vocab, draft = model
    torch.manual_seed(0)
    trainer = GRPOTrainer(target, build_draft(target, vocab, dtype=torch.float32), k=3, batch_size=1,
                          accumulation=2, log_path=tmp_path / "train_log.csv")
    drafter = Drafter(draft, k=3, version=0)
    rows = [{"id": f"r{i}", "domain": "chat", "pos": i, "messages": [{"role": "user", "content": q}]}
            for i, q in enumerate(["Hi, who are you?", "What is a prime number?", "Say hello in French.",
                                   "Give me a haiku about rain."])]
    loop = GRPOLoop(target, tokenizer, drafter, trainer, SamplePool(8, 2), k=3, group=3, union=(2, 2),
                    sync_every=1, max_new_tokens=12, check=True)
    summary = loop.run_sync(rows)
    trainer.close()
    assert summary["requests"] == 4 and all(r["match"] for r in loop.records)
    assert summary["publishes"] == summary["train_steps"] >= 1
    assert loop.records[2]["versions"][0] == 1  # the first publish reached the next request
    assert (tmp_path / "train_log.csv").read_text().count("\n") == len(loop.train_rows) + 1
