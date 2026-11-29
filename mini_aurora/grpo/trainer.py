"""GRPO trainer: off-policy GRPO on served traces, with Aurora's forward-KL loss kept as a dense anchor.

One ``step()`` (one version bump, what a publish carries):

1. take ``batch_size * accumulation`` traces; drop those whose staleness Δ = trainer version - sampling version
   exceeds ``max_staleness`` (proposal §4: "samples with staleness Δ > Δmax are discarded");
2. per trace: rewards (Eq. 1) of the G sampled paths in each round, group-normalized advantages, the reward
   token mask (guesses up to the first rejection), and log π_θ of every sampled token (``logprob.trace_logprobs``);
3. loss = - pg_coef · mean_paths(Eq. 3 surrogate) + β · Σ_i 0.8^i ploss_i, the second term being BP-04 / BP-06's
   forward-KL TTT loss on the same requests (``models.draft.forward_step``), β annealed linearly from ``beta`` to
   ``beta_min`` over ``beta_anneal_steps`` steps (0 = constant);
4. grad clip, AdamW; repeated ``ppo_epochs`` times on the same traces (the clip only matters for epochs > 1).

``pg_coef = 0`` turns this into the forward-KL-only online trainer under the *same* serving (sampled trees), the
Aurora-KL arm. Rounds drafted at a context position ≥ ``max_seq_len`` are left out of the GRPO term, and the KL
term truncates samples to ``max_seq_len`` (BP-06), both to bound memory.

``train_log.csv`` gets one row per step (columns in ``COLUMNS``).
"""

import csv
import time
from pathlib import Path

import torch

from mini_aurora.baseline.data import to_device
from mini_aurora.device import get_device
from mini_aurora.grpo.logprob import trace_logprobs
from mini_aurora.grpo.loss import LossConfig, grpo_token_terms, keep_fresh, path_objective, path_weights
from mini_aurora.grpo.reward import RewardConfig, group_advantages, token_mask
from mini_aurora.grpo.rollout import GRPOTrace
from mini_aurora.models.draft import forward_step, target_lm_head_weight, weighted_loss, wrap_eagle3
from mini_aurora.online.pool import SamplePool
from mini_aurora.online.trainer import collate_samples, gpu_memory_gb

GRPO_LR = 1e-5
COLUMNS = ["step", "skipped", "loss", "pg_loss", "kl_loss", "beta", "reward", "path_accepted", "informative",
           "is_weight", "clipped", "truncated", "staleness_mean", "staleness_max", "dropped_stale", "samples",
           "rounds", "rounds_skipped_len", "acc_0", "acc_1", "acc_2", "grad_norm", "lr", "pool_size", "step_s", "mem_gb"]


class GRPOTrainer:
    def __init__(
        self,
        target,
        draft,
        k: int = 6,
        lr: float = GRPO_LR,
        batch_size: int = 2,
        accumulation: int = 4,
        max_grad_norm: float = 0.5,
        max_seq_len: int | None = 2048,
        gradient_checkpointing: bool = True,
        reward: RewardConfig = RewardConfig(),
        loss: LossConfig = LossConfig(),
        pg_coef: float = 1.0,
        beta: float = 0.1,
        beta_min: float = 0.0,
        beta_anneal_steps: int = 0,
        max_staleness: int | None = 4,
        ppo_epochs: int = 1,
        device: torch.device | None = None,
        log_path: str | Path | None = None,
        step: int = 0,
    ) -> None:
        """``draft`` (e.g. B1 from ``load_draft``) is trained in place; ``step`` is its checkpoint step (the version)."""
        self.device = device or get_device()
        self.draft = draft
        self.eagle3 = wrap_eagle3(draft, gradient_checkpointing=gradient_checkpointing).train()
        self.lm_head = target_lm_head_weight(target)
        self.params = [p for p in self.eagle3.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(self.params, lr=lr, weight_decay=0.0)
        self.k, self.lr, self.batch_size, self.accumulation = k, lr, batch_size, accumulation
        self.max_grad_norm, self.max_seq_len = max_grad_norm, max_seq_len
        self.reward, self.loss_cfg, self.pg_coef = reward, loss, pg_coef
        self.beta0, self.beta_min, self.beta_anneal_steps = beta, beta_min, beta_anneal_steps
        self.max_staleness, self.ppo_epochs = max_staleness, ppo_epochs
        self.step_count = self.start_step = step
        self.peak_mem_gb = 0.0
        self._log = self._writer = None
        if log_path is not None:
            path = Path(log_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            self._log = open(path, "w", newline="")
            self._writer = csv.DictWriter(self._log, COLUMNS, extrasaction="ignore")
            self._writer.writeheader()

    @property
    def samples_per_step(self) -> int:
        return self.batch_size * self.accumulation

    def beta(self) -> float:
        """β for the next step: linear from ``beta`` to ``beta_min`` over ``beta_anneal_steps`` GRPO steps."""
        if self.beta_anneal_steps <= 0:
            return self.beta0
        frac = min(1.0, (self.step_count - self.start_step) / self.beta_anneal_steps)
        return self.beta0 + (self.beta_min - self.beta0) * frac

    def _rounds(self, trace: GRPOTrace) -> torch.Tensor:
        """Indices of the rounds the GRPO term uses (context position < ``max_seq_len``)."""
        if self.max_seq_len is None:
            return torch.arange(trace.rounds)
        return (trace.positions < self.max_seq_len).nonzero()[:, 0]

    def _prepare(self, trace: GRPOTrace) -> dict:
        """Rewards, advantages, masks and path weights for one trace (CPU, no gradients)."""
        idx = self._rounds(trace)
        accepted = trace.accepted[idx]
        rewards = self.reward(accepted, self.k)
        adv, informative = group_advantages(rewards)
        mask = token_mask(accepted, self.k)
        weights = path_weights(informative, accepted.shape[1], self.loss_cfg)
        return {"idx": idx, "rewards": rewards, "accepted": accepted, "adv": adv, "informative": informative,
                "mask": mask, "weights": weights}

    def _sub_trace(self, trace: GRPOTrace, idx: torch.Tensor) -> GRPOTrace:
        if idx.numel() == trace.rounds:
            return trace
        return GRPOTrace(trace.sample, trace.last_token, trace.positions[idx], trace.actions[idx],
                         trace.behavior_logp[idx], trace.accepted[idx], trace.versions[idx], trace.temperature,
                         trace.request_id)

    def step(self, pool: SamplePool | None = None, samples: list | None = None, timeout: float | None = None) -> dict:
        """One GRPO step on ``samples`` (``GRPOTrace``s), or on ``samples_per_step`` traces taken from ``pool``."""
        start = time.perf_counter()
        if samples is None:
            samples = pool.take(self.samples_per_step, timeout)
        fresh, deltas = keep_fresh(samples, self.step_count, self.max_staleness)
        row = {"step": self.step_count, "samples": len(fresh), "dropped_stale": len(samples) - len(fresh),
               "staleness_mean": sum(deltas) / len(deltas) if deltas else 0.0,
               "staleness_max": max(deltas, default=0), "pool_size": len(pool) if pool is not None else 0}
        beta = self.beta()
        if not fresh:
            return self._finish({**row, "skipped": True, "beta": beta}, start)

        prepared = [self._prepare(t) for t in fresh]
        total_w = sum(float(p["weights"].sum()) for p in prepared)
        use_pg = self.pg_coef != 0 and total_w > 0
        if not use_pg and beta == 0:
            return self._finish({**row, "skipped": True, "beta": beta}, start)
        subs = [self._sub_trace(t, p["idx"]) for t, p in zip(fresh, prepared)]
        micro_batches = [list(range(i, min(i + self.batch_size, len(fresh)))) for i in range(0, len(fresh), self.batch_size)]

        logp_old = None
        if use_pg and self.ppo_epochs > 1:
            with torch.no_grad():
                logp_old = [trace_logprobs(self.draft, s, self.device) for s in subs]

        stats = {"pg": 0.0, "kl": 0.0, "w": [], "clip": [], "trunc": [], "acces": None}
        for epoch in range(self.ppo_epochs):
            self.optimizer.zero_grad(set_to_none=True)
            pg_total, kl_total, acces = 0.0, 0.0, None
            for micro in micro_batches:
                if use_pg:
                    for i in micro:
                        p, sub = prepared[i], subs[i]
                        if float(p["weights"].sum()) == 0:
                            continue
                        logp = trace_logprobs(self.draft, sub, self.device)
                        old = logp.detach() if logp_old is None else logp_old[i]
                        dev = lambda x: x.to(self.device)  # noqa: E731
                        terms, st = grpo_token_terms(logp, old, dev(sub.behavior_logp), dev(p["adv"])[..., None],
                                                     self.loss_cfg)
                        objective = (path_objective(terms, dev(p["mask"])) * dev(p["weights"])).sum() / total_w
                        (-self.pg_coef * objective).backward()
                        pg_total += -objective.item()
                        if epoch == 0:
                            m = dev(p["mask"]) & (dev(p["weights"]) > 0)[..., None]
                            stats["w"].append(st["is_weight"][m])
                            stats["clip"].append(st["clipped"][m])
                            stats["trunc"].append(st["truncated"][m])
                if beta > 0:
                    features, attention_mask = collate_samples([fresh[i].sample for i in micro], self.max_seq_len,
                                                               self.lm_head.dtype)
                    features, attention_mask = to_device(features, attention_mask, self.device)
                    plosses, ac = forward_step(self.eagle3, features, self.lm_head, attention_mask)
                    kl = weighted_loss(plosses) / len(micro_batches)
                    (beta * kl).backward()
                    kl_total += kl.item()
                    ac = [x.item() / len(micro_batches) for x in ac]
                    acces = ac if acces is None else [a + b for a, b in zip(acces, ac)]
            grad_norm = torch.nn.utils.clip_grad_norm_(self.params, self.max_grad_norm).item()
            self.optimizer.step()
            if epoch == 0:
                stats["pg"], stats["kl"], stats["acces"] = pg_total, kl_total, acces
        self.optimizer.zero_grad(set_to_none=True)
        self.step_count += 1

        cat = lambda xs: torch.cat(xs).float().mean().item() if xs and sum(x.numel() for x in xs) else 0.0  # noqa: E731
        rewards = torch.cat([p["rewards"].flatten() for p in prepared])
        accepted = torch.cat([p["accepted"].flatten().float() for p in prepared])
        informative = torch.cat([p["informative"].float() for p in prepared])
        acces = stats["acces"] or []
        row.update({
            "step": self.step_count, "skipped": False, "loss": self.pg_coef * stats["pg"] + beta * stats["kl"], "pg_loss": stats["pg"],
            "kl_loss": stats["kl"], "beta": beta,
            "reward": rewards.mean().item() if rewards.numel() else 0.0,
            "path_accepted": accepted.mean().item() if accepted.numel() else 0.0,
            "informative": informative.mean().item() if informative.numel() else 0.0,
            "is_weight": cat(stats["w"]), "clipped": cat(stats["clip"]), "truncated": cat(stats["trunc"]),
            "rounds": sum(int(p["idx"].numel()) for p in prepared),
            "rounds_skipped_len": sum(t.rounds for t in fresh) - sum(int(p["idx"].numel()) for p in prepared),
            **{f"acc_{i}": a for i, a in enumerate(acces)},
            "grad_norm": grad_norm, "lr": self.optimizer.param_groups[0]["lr"],
        })
        return self._finish(row, start)

    def _finish(self, row: dict, start: float) -> dict:
        mem = gpu_memory_gb(self.device)
        self.peak_mem_gb = max(self.peak_mem_gb, mem)
        row = {**row, "step_s": time.perf_counter() - start, "mem_gb": mem}
        row.setdefault("skipped", False)
        if self._writer is not None:
            self._writer.writerow({k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in row.items()})
            self._log.flush()
        return row

    def close(self) -> None:
        if self._log is not None:
            self._log.close()
            self._log = self._writer = None
