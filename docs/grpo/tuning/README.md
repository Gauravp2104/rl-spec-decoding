# GRPO tuning runs: lr and β around the defaults (Phase 2)

Four `grpo` arms from B1 on the `mixed` stream (1,000 requests, held-out chat removed), one Zaratan H100 each,
2026-12-01, commit `086f09a`. Everything else is the `grpo` default (`grpo_common.sh`: async, G 8, T 1.0, ε 0.2,
c̄ 2, Δmax 4, 8 traces / step, publish every step, K 6 with the 3/8 union tree, seed 0). Evaluated with
`grpo_eval.sbatch` on B1's harness: 100 held-out chat requests at K 6 / top-k 3 / beam 8 and chain K 3, plus 100
code and 100 math requests on the chain, all `--check`. CI: 2,000-sample bootstrap over requests
(`mini_aurora.eval.bootstrap`).

| run | lr | β | held-out tree τ̄ (95% CI) | chain | code | math | lossless | tree tok/s |
|---|---|---|---|---|---|---|---|---|
| B1 (release `pt02-b1-v1`, H100) | – | – | 1.702 (1.610–1.797) | 0.970 | 1.400 | 1.369 | 400/400 | 42.9 |
| `lr3e-6` | 3e-6 | 0.1 | 1.708 (1.609–1.810) | 0.984 | 1.462 | 1.443 | 400/400 | 42.5 |
| `lr3e-5` | 3e-5 | 0.1 | 1.681 (1.583–1.782) | 0.947 | 1.559 | 1.538 | 400/400 | 42.4 |
| `beta0.03` | 1e-5 | 0.03 | 1.699 (1.601–1.797) | 0.963 | 1.471 | 1.451 | 400/400 | 42.7 |
| `beta0.3` | 1e-5 | 0.3 | 1.735 (1.633–1.839) | 0.988 | 1.543 | 1.523 | 400/400 | 43.4 |

Live numbers on the training stream (sampled paths + union tree, `summary.json`):

| run | live τ̄ | first 50 | last 50 | sampled-path L | GRPO steps | stale drops | Δ mean | train wall |
|---|---|---|---|---|---|---|---|---|
| `lr3e-6` | 2.330 | 2.226 | 2.387 | 1.112 | 125 | 0 | 0.0 | 50 min |
| `lr3e-5` | 2.319 | 2.231 | 2.408 | 1.189 | 125 | 0 | 0.0 | 50 min |
| `beta0.03` | 2.312 | 2.232 | 2.387 | 1.167 | 125 | 0 | 0.0 | 50 min |
| `beta0.3` | 2.368 | 2.265 | 2.466 | 1.157 | 125 | 0 | 0.0 | 49 min |

- **Held-out chat does not move.** All four tree τ̄ sit at B1's 1.702 and every CI contains it; the spread
  (1.681–1.735) is inside one CI width. The lr values bracket the default 1e-5 and the β values bracket the default
  0.1, so the default setting is not expected to behave differently on this stream.
- **Code and math improve** on the chain, +0.06 to +0.16 over B1 (1.400 / 1.369), with the larger gains at
  lr 3e-5 and β 0.3. Both domains are a third of the `mixed` stream each (316 chat / 331 code / 353 math
  requests); the held-out chat requests are not. The draft adapts in-domain and the gain does not transfer.
- **The async loop ran on-policy in practice.** Δ = 0 on every step and no trace was dropped: the trainer keeps
  up with serving at 8 traces per step, so stale traces never arrive. Live τ̄ rises by about 0.15 from the first
  to the last 50 requests, mostly on code and math.
- **Lossless everywhere**: 1,600 / 1,600 serves match target-only decoding.

Cost: 4 × (50 min train + 21 min eval) on one H100 each, about 4.7 H100-h (≈ 680 SU). Files: per run
`config.json`, `summary.json`, `train_log.csv`, `requests.jsonl` (per-request live log) and `eval/` (the four
serve logs and summaries). Reproduce:
`WORK=... GPU=h100:1 ARMS=grpo EXTRA="--lr 3e-6" TAG=lr3e-6 bash mini_aurora/zaratan/submit_grpo.sh` (and the
other three), then `python -m mini_aurora.grpo.table <grpo root>`.
