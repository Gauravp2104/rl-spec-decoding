"""Online off-policy GRPO from B1 (Phase 2): serve a stream with sampled draft trees, train on the traces, hot-swap.

    python -m mini_aurora.grpo.loop --draft outputs/pt02_b1 --out outputs/grpo/grpo_async --mode async -n 1000
    python -m mini_aurora.grpo.loop --draft outputs/pt02_b1 --out outputs/grpo/grpo_sync --mode sync --sync-every 1
    python -m mini_aurora.grpo.loop --draft outputs/pt02_b1 --out outputs/grpo/kl_only --pg-coef 0   # Aurora-KL arm
    python -m mini_aurora.grpo.loop --draft outputs/pt02_b1 --out outputs/grpo/dev -n 8 --max-new-tokens 32 \
        --batch-size 1 --accumulation 2 --check                                                     # smoke test

``--draft`` is B1 (release ``pt02-b1-v1``: ``gh release download pt02-b1-v1 -D outputs/pt02_b1``), a checkpoint
file or a directory with ``latest.txt``. The served draft and the trainer's fp32 copy both load it; versions count
on from its step (13736), so staleness is trainer version - served version as in BP-06.

The loop is BP-06's ``OnlineLoop`` (sync: serve B requests, train M steps; async: serving and training threads
sharing the bounded pool and the pending-weights slot) with two parts replaced:

- serving: ``rollout.grpo_generate`` (G sampled chains of depth K, merged with the baseline tree, one lossless
  verify pass), pushing a ``GRPOTrace`` per request;
- training: ``trainer.GRPOTrainer`` (staleness filter, Eq. 3 surrogate + β forward-KL anchor), publishing every
  ``--sync-every`` GRPO steps.

The BP-04 held-out chat requests (``chat-00900`` … ``chat-00999``, B1's τ̄ 1.702 evaluation set) are skipped by
default, so the trained draft can be evaluated on them afterwards with the same harness as B1
(``grpo_eval.sbatch``: ``serve -k 6 --tree-topk 3 --tree-beam 8 --heldout --check``).

Writes ``<out>/requests.jsonl`` (BP-05 records + ``index``, ``trainer_version``, ``staleness``, ``path_accepted``,
``tree_nodes``), ``<out>/train_log.csv`` (``trainer.COLUMNS``), ``<out>/config.json``, ``<out>/summary.json`` and
the final draft in ``<out>/checkpoints`` (BP-04 format).
"""

import argparse
import json
import time
from pathlib import Path

import torch

from mini_aurora.baseline.checkpoint import latest_checkpoint, load_draft, save_draft
from mini_aurora.device import get_device
from mini_aurora.grpo import BASELINE_TREE
from mini_aurora.grpo.loss import LossConfig
from mini_aurora.grpo.reward import RewardConfig
from mini_aurora.grpo.rollout import grpo_generate
from mini_aurora.grpo.trainer import GRPO_LR, GRPOTrainer
from mini_aurora.models.target import load_target, load_tokenizer
from mini_aurora.online.loop import OnlineLoop, mean_tau
from mini_aurora.online.pool import SamplePool
from mini_aurora.online.publish import snapshot
from mini_aurora.server.drafter import Drafter
from mini_aurora.server.log import RequestLog, request_record
from mini_aurora.server.reference import encode_messages, reference_generate
from mini_aurora.server.serve import DEFAULT_STREAM, heldout_ids, summarize


def resolve_checkpoint(path: str | Path) -> Path:
    path = Path(path)
    if path.is_dir():
        resolved = latest_checkpoint(path)
        if resolved is None:
            raise FileNotFoundError(f"no latest.txt in {path}")
        return resolved
    return path


def load_stream(path: str | Path, n: int | None, domain: str | None = None, exclude: set[str] | None = None,
                skip: int = 0) -> list[dict]:
    """``n`` stream rows (all if None) after the first ``skip``, optionally one domain, leaving out IDs in ``exclude``.

    ``skip`` counts rows that pass the domain / exclude filters, so ``skip=1000`` starts right after what a run with
    ``n=1000`` and the same filters trained on.
    """
    rows, seen = [], 0
    with open(path) as f:
        for line in f:
            row = json.loads(line)
            if (domain is None or row["domain"] == domain) and (not exclude or row["id"] not in exclude):
                seen += 1
                if seen <= skip:
                    continue
                rows.append(row)
                if n is not None and len(rows) == n:
                    break
    return rows


class GRPOLoop(OnlineLoop):
    def __init__(self, target, tokenizer, drafter: Drafter, trainer: GRPOTrainer, pool: SamplePool, k: int = 6,
                 group: int = 8, temperature: float = 1.0, union: tuple[int, int] | None = BASELINE_TREE[1:],
                 **kwargs) -> None:
        super().__init__(target, tokenizer, drafter, trainer, pool, greedy=True, **kwargs)
        self.k, self.group, self.temperature, self.union = k, group, temperature, union
        self.generator = torch.Generator(device=target.model.device).manual_seed(self.seed)

    def serve_one(self, row: dict, index: int, put=None) -> dict:
        with self.device_lock:
            self.slot.apply(self.drafter)
            trainer_version = self.trainer.step_count
            ids = encode_messages(self.tokenizer, row["messages"], self.target.model.device)
            out = grpo_generate(self.target, self.drafter, ids, self.max_new_tokens, k=self.k, group=self.group,
                                temperature=self.temperature, union=self.union, generator=self.generator,
                                request_id=row["id"])
            extra = {"domain": row.get("domain"), "pos": row.get("pos")}
            if self.check:
                ref = reference_generate(self.target, ids, self.max_new_tokens)
                extra["match"] = torch.equal(out.new_ids, ref.new_ids)
            record = request_record(out, row["id"], **extra)
        (put or self.pool.put)(out.trace)  # outside the lock: may block on a full pool
        rounds = len(out.path_accepted)
        record = {"index": index, **record, "trainer_version": trainer_version,
                  "trainer_version_end": self.trainer.step_count,
                  "staleness": trainer_version - self.drafter.version, "pool_size": len(self.pool),
                  "path_accepted": round(sum(out.path_accepted) / rounds, 4) if rounds else 0.0,
                  "tree_nodes": round(sum(out.tree_nodes) / rounds, 2) if rounds else 0.0}
        self.records.append(record)
        if self.log is not None:
            self.log.write(record)
        if self.verbose:
            match = f"  match={record['match']}" if self.check else ""
            print(f"req {index:4d}  {record['domain'] or '':4s}  {record['new_tokens']:4d} tok  τ̄ "
                  f"{record['mean_accepted']:.2f}  paths {record['path_accepted']:.2f}  nodes {record['tree_nodes']:5.1f}"
                  f"  v{self.drafter.version}/t{trainer_version}  pool {record['pool_size']:3d}  "
                  f"{record['tokens_per_s']:5.1f} tok/s{match}", flush=True)
        return record

    def train_one(self, timeout: float | None = None) -> dict:
        samples = self.pool.take(self.trainer.samples_per_step, timeout)
        with self.device_lock:
            row = self.trainer.step(self.pool, samples=samples)
            done = self.trainer.step_count - self.trainer.start_step
            if not row["skipped"] and done % self.sync_every == 0:
                self.slot.publish(snapshot(self.trainer.draft, self.trainer.step_count))
                row["published"] = True
        self.train_rows.append(row)
        if self.verbose:
            if row["skipped"]:
                print(f"  step skipped (dropped {row['dropped_stale']} stale)", flush=True)
            else:
                print(f"  step {row['step']}  loss {row['loss']:.4f}  pg {row['pg_loss']:.4f}  kl {row['kl_loss']:.3f}"
                      f"  β {row['beta']:.3f}  R {row['reward']:.2f}  inf {row['informative']:.2f}  w {row['is_weight']:.2f}"
                      f"  Δ {row['staleness_mean']:.1f}  drop {row['dropped_stale']}  {row['step_s']:.1f}s"
                      f"  {row['mem_gb']:.1f} GB" + ("  -> publish" if row.get("published") else ""), flush=True)
        return row

    def summary(self, seconds: float, window: int = 50) -> dict:
        base = super().summary(seconds, window)
        rows = [r for r in self.train_rows if not r["skipped"]]
        paths = [r["path_accepted"] for r in self.records if r["rounds"]]
        base.update({
            "train_steps": len(rows),
            "skipped_steps": len(self.train_rows) - len(rows),
            "dropped_stale": sum(r["dropped_stale"] for r in self.train_rows),
            "staleness_mean": round(sum(r["staleness_mean"] for r in rows) / len(rows), 3) if rows else 0.0,
            "path_accepted": round(sum(paths) / len(paths), 4) if paths else 0.0,
            f"tau_last_{window}": round(mean_tau(self.records[-window:]), 4),
        })
        return base


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--draft", required=True, help="B1 checkpoint file or directory (release pt02-b1-v1)")
    p.add_argument("--out", required=True, help="run directory, e.g. outputs/grpo/<arm>")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--mode", choices=["sync", "async"], default="async")
    p.add_argument("--stream", default=DEFAULT_STREAM)
    p.add_argument("-n", type=int, default=None, help="number of requests (default: the whole stream)")
    p.add_argument("--skip", type=int, default=0,
                   help="leave out the first N (filtered) stream rows, e.g. 1000 = the rows a -n 1000 run trained on")
    p.add_argument("--domain", default=None, choices=["chat", "code", "math"])
    p.add_argument("--include-heldout", action="store_true", help="also train on the BP-04 held-out chat requests")
    # drafting
    p.add_argument("-k", type=int, default=BASELINE_TREE[0], help="draft depth K")
    p.add_argument("--group", type=int, default=8, help="G: sampled paths per round")
    p.add_argument("--temperature", type=float, default=1.0, help="behavior sampling temperature")
    p.add_argument("--union-topk", type=int, default=BASELINE_TREE[1], help="baseline tree verified with the samples")
    p.add_argument("--union-beam", type=int, default=BASELINE_TREE[2])
    p.add_argument("--no-union", action="store_true", help="verify the G samples alone")
    p.add_argument("--max-new-tokens", type=int, default=128)
    # reward and loss
    p.add_argument("--lam", type=float, default=0.0, help="λ in Eq. 1")
    p.add_argument("--kappa", type=float, default=0.0, help="κ in Eq. 1 (wasted-token cost)")
    p.add_argument("--eta", type=float, default=0.0, help="η in Eq. 1 (full-path bonus)")
    p.add_argument("--clip-eps", type=float, default=0.2)
    p.add_argument("--is-cap", type=float, default=2.0, help="c̄: truncation of the importance weight")
    p.add_argument("--keep-flat-groups", action="store_true", help="count zero-variance groups in the average")
    p.add_argument("--max-staleness", type=int, default=4, help="Δmax; -1 keeps every trace")
    p.add_argument("--pg-coef", type=float, default=1.0, help="0 = forward-KL-only (Aurora) arm")
    p.add_argument("--beta", type=float, default=0.1, help="β: forward-KL anchor weight")
    p.add_argument("--beta-min", type=float, default=0.0)
    p.add_argument("--beta-anneal-steps", type=int, default=0, help="linear β anneal length (0 = constant)")
    p.add_argument("--ppo-epochs", type=int, default=1)
    # optimization and loop
    p.add_argument("--lr", type=float, default=GRPO_LR)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--accumulation", type=int, default=4)
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--max-seq-len", type=int, default=2048)
    p.add_argument("--no-grad-ckpt", action="store_true")
    p.add_argument("--sync-every", type=int, default=1, help="publish every N GRPO steps")
    p.add_argument("--serve-batch", type=int, default=None, help="sync: requests per round (default batch x accum)")
    p.add_argument("--train-steps", type=int, default=1, help="sync: GRPO steps per round")
    p.add_argument("--max-pool-size", type=int, default=64)
    p.add_argument("--buffer-threshold", type=int, default=None)
    p.add_argument("--bf16", action="store_true", help="bf16 target and served draft (default fp32; trainer fp32)")
    p.add_argument("--check", action="store_true", help="compare each output with target-only greedy (slow)")
    p.add_argument("--no-save-draft", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default=None)
    p.add_argument("--quiet", action="store_true")
    args = p.parse_args()

    out = Path(args.out)
    if (out / "requests.jsonl").exists():
        if not args.overwrite:
            raise SystemExit(f"{out / 'requests.jsonl'} exists; pass --overwrite or pick another --out")
        (out / "requests.jsonl").unlink()
    out.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    device = get_device(args.device)
    dtype = torch.bfloat16 if args.bf16 else torch.float32
    target, tokenizer = load_target(device=device, dtype=dtype), load_tokenizer()
    ckpt_path = resolve_checkpoint(args.draft)
    served, ckpt = load_draft(target, ckpt_path, device=device, dtype=dtype)
    drafter = Drafter(served, k=args.k, version=ckpt["step"])
    train_draft, _ = load_draft(target, ckpt_path, device=device, dtype=torch.float32)
    trainer = GRPOTrainer(
        target, train_draft, k=args.k, lr=args.lr, batch_size=args.batch_size, accumulation=args.accumulation,
        max_grad_norm=args.max_grad_norm, max_seq_len=args.max_seq_len, gradient_checkpointing=not args.no_grad_ckpt,
        reward=RewardConfig(args.lam, args.kappa, args.eta),
        loss=LossConfig(args.clip_eps, args.is_cap, not args.keep_flat_groups), pg_coef=args.pg_coef,
        beta=args.beta, beta_min=args.beta_min, beta_anneal_steps=args.beta_anneal_steps,
        max_staleness=None if args.max_staleness < 0 else args.max_staleness, ppo_epochs=args.ppo_epochs,
        device=device, log_path=out / "train_log.csv", step=ckpt["step"],
    )
    pool = SamplePool(args.max_pool_size, args.buffer_threshold or trainer.samples_per_step)
    rows = load_stream(args.stream, args.n, args.domain, None if args.include_heldout else heldout_ids(), args.skip)
    union = None if args.no_union else (args.union_topk, max(args.union_beam, args.union_topk))
    config = {**vars(args), "draft_file": str(ckpt_path), "start_version": ckpt["step"], "requests": len(rows),
              "samples_per_step": trainer.samples_per_step, "buffer_threshold": pool.buffer_threshold,
              "serve_batch": args.serve_batch or trainer.samples_per_step, "union": union,
              "device": device.type, "dtype": str(dtype).split(".")[-1]}
    (out / "config.json").write_text(json.dumps(config, indent=2))
    print(json.dumps(config, indent=2))

    start = time.perf_counter()
    with RequestLog(out / "requests.jsonl") as log:
        loop = GRPOLoop(target, tokenizer, drafter, trainer, pool, k=args.k, group=args.group,
                        temperature=args.temperature, union=union, sync_every=args.sync_every,
                        max_new_tokens=args.max_new_tokens, seed=args.seed, check=args.check, log=log,
                        verbose=not args.quiet)
        try:
            if args.mode == "sync":
                summary = loop.run_sync(rows, args.serve_batch, args.train_steps)
            else:
                summary = loop.run_async(rows)
        finally:
            trainer.close()
    summary["domains"] = summarize(loop.records)
    summary["wall_s"] = round(time.perf_counter() - start, 1)
    if not args.no_save_draft:
        summary["checkpoint"] = str(save_draft(trainer.draft, out / "checkpoints", trainer.step_count, config=config))
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"run -> {out}")
    if args.check and not all(r["match"] for r in loop.records):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
