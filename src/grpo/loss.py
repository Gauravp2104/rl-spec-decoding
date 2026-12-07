"""Off-policy GRPO objective (proposal Eq. 3) and the staleness filter.

Per sampled token (round r, path j, depth i), with μ the behavior (served, possibly stale) draft, π_old the
trainer's weights at the start of this update (detached) and π_θ the weights being optimized:

    w = min(π_old / μ, c̄)                          truncated importance weight (detached): corrects for staleness
    ρ = π_θ / π_old                                 trust-region ratio
    ℓ = w · min(ρ Â_j, clip(ρ, 1 - ε, 1 + ε) Â_j)

This is Eq. (3) with its ratio π_θ / μ factorized as (π_old / μ)(π_θ / π_old), the decoupled form: the stale
part only re-weights (and is truncated at c̄, bounding variance), the clip only limits how far one update moves
from the current weights. On the first (often only) epoch of an update ρ = 1, so the gradient is w Â ∇log π_θ.

Each path's tokens are averaged over its masked positions (1/|a_j|), then paths are averaged over the batch.
Paths of groups with zero reward variance have Â = 0 and are left out of the average by default (they carry no
signal and would only shrink the step). The objective is maximized, so the returned loss is its negative.
"""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class LossConfig:
    clip_eps: float = 0.2  # ε
    is_cap: float = 2.0  # c̄
    drop_flat_groups: bool = True


def staleness(trainer_version: int, trace_version: int) -> int:
    """Δ: trainer optimizer steps since the draft that sampled the trace."""
    return trainer_version - trace_version


def keep_fresh(traces: list, trainer_version: int, max_staleness: int | None) -> tuple[list, list[int]]:
    """Traces with Δ <= ``max_staleness`` (None keeps all); also returns every trace's Δ."""
    deltas = [staleness(trainer_version, t.version) for t in traces]
    if max_staleness is None:
        return list(traces), deltas
    return [t for t, d in zip(traces, deltas) if d <= max_staleness], deltas


def grpo_token_terms(
    logp: torch.Tensor,
    logp_old: torch.Tensor,
    logp_behavior: torch.Tensor,
    advantages: torch.Tensor,
    cfg: LossConfig,
) -> tuple[torch.Tensor, dict]:
    """Per-token surrogate ℓ (same shape as ``logp``, e.g. (R, G, K)) and diagnostics.

    ``advantages`` broadcasts over the token axis ((R, G, 1) or (R, G, K)).
    """
    w = torch.exp(logp_old - logp_behavior).clamp(max=cfg.is_cap).detach()
    ratio = torch.exp(logp - logp_old.detach())
    surr = torch.minimum(ratio * advantages, ratio.clamp(1 - cfg.clip_eps, 1 + cfg.clip_eps) * advantages)
    stats = {
        "is_weight": w,
        "clipped": ((ratio - 1).abs() > cfg.clip_eps).float(),
        "truncated": (torch.exp(logp_old - logp_behavior) > cfg.is_cap).float(),
    }
    return w * surr, stats


def path_objective(terms: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """(R, G) mean of the masked per-token terms over each path's tokens (0 for a path with no tokens)."""
    m = mask.float()
    return (terms * m).sum(-1) / m.sum(-1).clamp(min=1.0)


def path_weights(informative: torch.Tensor, g: int, cfg: LossConfig) -> torch.Tensor:
    """(R, G) 0/1 weight of each path in the batch average."""
    keep = informative if cfg.drop_flat_groups else torch.ones_like(informative)
    return keep[:, None].float().expand(-1, g)
