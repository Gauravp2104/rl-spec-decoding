"""Trainer-side log π_θ of the sampled draft tokens, recomputed from a request's stored target states.

Drafting at context length n (``Drafter.propose`` / ``rollout.sample_paths``) reads only the last position
p = n - 1 of each backbone step, and the draft's TTT attention gives that position a simple dependency structure:

- step 0: input ``embed(x_{p+1}) ‖ fc(aux_p)``; the query (RoPE p) attends causally to the step-0 keys of
  positions 0..p. Those keys depend only on committed tokens and their aux states, so a single causal pass over
  the request's final sequence (the same pass Aurora's TTT step 0 makes) gives every round's step 0 at once.
- step s ≥ 1: input ``embed(a_s) ‖ h_{s-1}`` at position p, query RoPE p + s, attending to the step-0 keys of
  0..p plus that position's own keys from steps 1..s (the diagonal cache entries).

So log π_θ(a_{s+1} | s_{s+1}) for all rounds R and paths G costs one N-token step-0 pass plus K - 1
single-position steps over a batch of R × G, instead of R × G × K full-context passes. ``path_logprobs`` runs
that with gradients, using the draft's own layer weights; ``rollout.sample_paths`` is the reference it must match.
"""

import math

import torch

from mini_aurora.grpo.rollout import GRPOTrace

from aurora.models.draft.llama3_eagle import apply_rotary_pos_emb, repeat_kv  # noqa: I001


def _single_position_step(draft, emb, hidden, k0, v0, prefix_mask, diag_k, diag_v, rope_pos):
    """One TTT step for a batch of B single positions; appends this step's key / value to ``diag_k`` / ``diag_v``.

    ``emb`` / ``hidden`` (B, H), ``k0`` / ``v0`` (heads, N, hd) step-0 keys (after repeat_kv, with RoPE),
    ``prefix_mask`` (B, N) additive (0 where t <= p, min elsewhere), ``rope_pos`` (B,) = p + step.
    """
    layer = draft.midlayer
    attn = layer.self_attn
    b = emb.shape[0]
    residual = hidden
    x = torch.cat([layer.input_layernorm(emb), layer.hidden_norm(hidden)], dim=-1)[:, None]  # (B, 1, 2H)
    q = attn.q_proj(x).view(b, 1, attn.num_heads, attn.head_dim).transpose(1, 2)  # (B, nh, 1, hd)
    k = attn.k_proj(x).view(b, 1, attn.num_key_value_heads, attn.head_dim).transpose(1, 2)
    v = attn.v_proj(x).view(b, 1, attn.num_key_value_heads, attn.head_dim).transpose(1, 2)
    cos, sin = attn.rotary_emb(q, seq_len=int(rope_pos.max()) + 1)
    q, k = apply_rotary_pos_emb(q, k, cos.to(q.device), sin.to(q.device), rope_pos.view(b, 1))
    k = repeat_kv(k, attn.num_key_value_groups)[:, :, 0]  # (B, nh, hd)
    v = repeat_kv(v, attn.num_key_value_groups)[:, :, 0]
    q = q[:, :, 0]
    diag_k.append(k)
    diag_v.append(v)

    scale = 1.0 / math.sqrt(attn.head_dim)
    scores0 = torch.einsum("bhd,htd->bht", q, k0) * scale + prefix_mask[:, None, :]  # (B, nh, N)
    diag = torch.stack([(q * ki).sum(-1) * scale for ki in diag_k], dim=-1)  # (B, nh, s)
    weights = torch.softmax(torch.cat([scores0, diag], dim=-1), dim=-1, dtype=torch.float32).to(q.dtype)
    n = k0.shape[1]
    out = torch.einsum("bht,htd->bhd", weights[..., :n], v0)
    out = out + (weights[..., n:, None] * torch.stack(diag_v, dim=2)).sum(dim=2)
    out = attn.o_proj(out.reshape(b, attn.num_heads * attn.head_dim))
    hidden = residual + out
    return hidden + layer.mlp(layer.post_attention_layernorm(hidden))


def path_logprobs(
    draft,
    aux_hidden: torch.Tensor,
    shifted_ids: torch.Tensor,
    positions: torch.Tensor,
    actions: torch.Tensor,
    temperature: float = 1.0,
) -> torch.Tensor:
    """log π_θ(a_{r,j,s} | s_{r,j,s}) for every round r, path j, depth s; (R, G, K), differentiable.

    ``aux_hidden`` (1, N, 3h) target aux states of the request's sequence, ``shifted_ids`` (1, N) its tokens
    shifted left by one (position t holds x_{t+1}), ``positions`` (R,) the context position each round drafted
    from, ``actions`` (R, G, K) the sampled draft-vocab IDs.
    """
    r, g, k = actions.shape
    if r == 0:
        return actions.new_zeros(actions.shape, dtype=torch.float32)
    dtype = next(draft.fc.parameters()).dtype
    device = aux_hidden.device
    n = int(positions.max()) + 1  # later positions are never attended to by any round
    aux_hidden, shifted_ids = aux_hidden[:, :n], shifted_ids[:, :n]

    hidden = draft.project_hidden_states(aux_hidden.to(dtype))
    embeds = draft.embed_input_ids(shifted_ids.clamp(0, draft.target_vocab_size - 1)).to(dtype)
    mask = draft.prepare_decoder_attention_mask(
        attention_mask=torch.ones_like(shifted_ids), hidden_states=hidden, batch_size=1, seq_length=n,
        past_key_values_length=0,
    )
    h0, cache_keys, cache_values = draft.backbone(
        input_embeds=embeds, hidden_states=hidden, attention_mask=mask,
        position_ids=torch.arange(n, device=device)[None], use_cache=True,
    )
    k0, v0 = cache_keys[0, :, 0], cache_values[0, :, 0]  # (nh, N, hd)

    def logp_of(h: torch.Tensor, chosen: torch.Tensor) -> torch.Tensor:
        logits = draft.compute_logits(h).float() / temperature
        return torch.log_softmax(logits, dim=-1).gather(-1, chosen[..., None])[..., 0]

    h = h0[0, positions]  # (R, H)
    out = [logp_of(h[:, None].expand(r, g, -1), actions[:, :, 0])]  # depth 1: one state per round
    if k > 1:
        flat = actions.reshape(r * g, k)
        pos = positions.repeat_interleave(g)  # (B,)
        h = h.repeat_interleave(g, dim=0)
        t = torch.arange(n, device=device)
        prefix_mask = torch.zeros(r * g, n, dtype=dtype, device=device)
        prefix_mask.masked_fill_(t[None] > pos[:, None], torch.finfo(dtype).min)
        d2t = draft.d2t
        diag_k, diag_v = [], []
        for s in range(1, k):
            prev = flat[:, s - 1]
            emb = draft.embed_input_ids(prev + d2t[prev]).to(dtype)
            h = _single_position_step(draft, emb, h, k0, v0, prefix_mask, diag_k, diag_v, pos + s)
            out.append(logp_of(h, flat[:, s]).view(r, g))
    return torch.stack(out, dim=-1)


def trace_logprobs(draft, trace: GRPOTrace, device: torch.device) -> torch.Tensor:
    """``path_logprobs`` for one ``GRPOTrace`` (moved to ``device``)."""
    sample = trace.sample
    ids = sample.input_ids.to(device)
    shifted = torch.cat([ids[:, 1:], trace.last_token.to(device).view(1, 1)], dim=1)
    return path_logprobs(
        draft, sample.hidden_states.to(device), shifted, trace.positions.to(device), trace.actions.to(device),
        trace.temperature,
    )
