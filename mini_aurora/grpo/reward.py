"""Reward (proposal Eq. 1) and group-normalized advantages.

For a sampled path a = (a_1..a_K) with accepted length L(a) in {0..K}:

    R(a) = L(a) - λ κ (K - L(a)) + η 1[L(a) = K]

κ is the cost of one wasted draft token relative to a target pass, λ trades acceptance against that waste, and η
is a bonus for a fully accepted path. With λ = η = 0 the reward is the accepted length itself.

The G paths drafted from one context form a group; the advantage is ``(R_j - mean(R)) / (std(R) + eps)``. A group
whose rewards are all equal has zero advantage and carries no policy-gradient signal (``informative`` is False).
"""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class RewardConfig:
    lam: float = 0.0  # λ
    kappa: float = 0.0  # κ: draft-to-target latency ratio
    eta: float = 0.0  # η: full-path bonus

    def __call__(self, accepted: torch.Tensor, k: int) -> torch.Tensor:
        """``accepted`` (..., G) integer accepted lengths -> float rewards of the same shape."""
        a = accepted.float()
        return a - self.lam * self.kappa * (k - a) + self.eta * (accepted == k).float()


def group_advantages(rewards: torch.Tensor, eps: float = 1e-6) -> tuple[torch.Tensor, torch.Tensor]:
    """``rewards`` (R, G) -> ``(advantages (R, G), informative (R,) bool)``, normalized within each row."""
    mean = rewards.mean(-1, keepdim=True)
    std = rewards.std(-1, unbiased=False, keepdim=True)
    informative = std.squeeze(-1) > eps
    adv = torch.where(informative[:, None], (rewards - mean) / (std + eps), torch.zeros_like(rewards))
    return adv, informative


def token_mask(accepted: torch.Tensor, k: int) -> torch.Tensor:
    """(R, G, K) bool: the tokens that receive reward gradient.

    Guesses 1..L were accepted and guess L + 1 was the first rejection; later guesses were never looked at by the
    verifier, so they get no gradient through the reward term (proposal §4).
    """
    i = torch.arange(k, device=accepted.device)
    return i < (accepted[..., None] + 1).clamp(max=k)
