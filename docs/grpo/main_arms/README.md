# GRPO main arms from B1 on `mixed`, plus β 0.3 on-policy (Phase 2)

The main Phase 2 arms from B1 on the `mixed` stream (1,000 requests, held-out chat removed), one Zaratan H100 each,
2026-12-02. Round 1 is the five arms at their defaults (commit `086f09a`). Round 2 reruns `grpo` and `grpo_sync` at
β 0.3 / lr 1e-5, the best tuning setting (commit `67cb48f`). Everything else is the `grpo_common.sh` default
(G 8, T 1.0, ε 0.2, c̄ 2, Δmax 4, 8 traces / step, publish every step, K 6 with the 3/8 union tree, seed 0).
Staleness is not forced: the loop runs on-policy. Evaluated with `grpo_eval.sbatch` on B1's harness:
- 100 held-out chat requests on the K 6 / top-k 3 / beam 8 tree and on the K 3 chain;
- 100 code and 100 math requests on the chain;
- all `--check`, with a 2,000-sample bootstrap CI over requests (`mini_aurora.eval.bootstrap`).

| run | mode | lr | β | held-out tree τ̄ (95% CI) | chain | code | math | lossless | tree tok/s |
|---|---|---|---|---|---|---|---|---|---|
| `b1` (release `pt02-b1-v1`) | – | – | – | 1.702 (1.610–1.797) | 0.970 | 1.400 | 1.369 | 400/400 | 42.8 |
| `kl` (no PG term) | async | 1e-5 | 1.0 | 1.741 (1.640–1.842) | 0.986 | 1.591 | 1.552 | 400/400 | 42.6 |
| `grpo` | async | 1e-5 | 0.1 | 1.712 (1.616–1.813) | 0.980 | 1.513 | 1.484 | 400/400 | 42.2 |
| `grpo_sync` | sync | 1e-5 | 0.1 | 1.712 (1.616–1.813) | 0.980 | 1.513 | 1.484 | 400/400 | 41.6 |
| `grpo_beta0.3` | async | 1e-5 | 0.3 | 1.735 (1.633–1.839) | 0.988 | 1.543 | 1.523 | 400/400 | 42.6 |
| `grpo_sync_beta0.3` | sync | 1e-5 | 0.3 | 1.729 (1.627–1.833) | 0.986 | 1.546 | 1.525 | 400/400 | 42.4 |

`static` (no training) has no eval: its served draft is B1.

Live numbers on the training stream (sampled paths + union tree, `summary.json`):

| run | live τ̄ | first 50 | last 50 | chat | code | math | sampled-path L | GRPO steps | stale drops | Δ mean | train wall |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `static` | 2.259 | 2.225 | 2.273 | 1.820 | 2.535 | 2.477 | 1.009 | 0 | 0 | 0.0 | 50 min |
| `kl` | 2.388 | 2.261 | 2.484 | 1.874 | 2.689 | 2.681 | 1.105 | 125 | 0 | 0.0 | 49 min |
| `grpo` | 2.342 | 2.258 | 2.405 | 1.841 | 2.644 | 2.617 | 1.164 | 125 | 0 | 0.0 | 50 min |
| `grpo_sync` | 2.342 | 2.258 | 2.405 | 1.841 | 2.644 | 2.617 | 1.164 | 125 | 0 | 0.0 | 50 min |
| `grpo_beta0.3` | 2.368 | 2.266 | 2.466 | 1.858 | 2.666 | 2.656 | 1.157 | 125 | 0 | 0.0 | 50 min |
| `grpo_sync_beta0.3` | 2.365 | 2.266 | 2.439 | 1.857 | 2.664 | 2.651 | 1.157 | 125 | 0 | 0.0 | 50 min |

- **Held-out chat tree τ̄ does not separate from B1.** Every CI contains B1's 1.702. β 0.3 is the best GRPO
  setting (+0.03 over B1, +0.02 over β 0.1), and `grpo_beta0.3` reproduces the `beta0.3` tuning run
  (`../tuning/beta0.3`) to the third decimal on tree, code and math.
- **Code and math improve**: GRPO at β 0.3 gains +0.14 / +0.15 on the chain over B1, but the `kl` arm (forward-KL only)
  is still ahead on both (+0.19 / +0.18). The accepted-length reward raises the sampled-path L (1.16 vs 1.11 for `kl`)
  without beating `kl` on the served tree or chain.
- **Async = sync on one GPU.** Δ = 0 on every step, the IS weight is 1.0 throughout and nothing is clipped or
  dropped: the trainer keeps up with serving at 8 traces per step. At β 0.1 the two runs are identical. At β 0.3
  their `train_log.csv` losses match for the first 67 steps and then drift by floating-point noise (tree τ̄ 1.735
  vs 1.729), inside one CI.
- **Training is stable.** At β 0.3 the reward rises from 1.02 (first 25 steps) to 1.13 (last 25), grad norm stays
  near 7.4, no step is skipped.
- **Lossless everywhere**: 2,400 / 2,400 serves match target-only decoding.

Notes: the `grpo_sync` eval job hit the course scratch quota after its four serves had finished, so its
`eval/summary.json` was rebuilt from the serve logs with `mini_aurora.server.serve.summarize` (see its
`timings.json`). Cost: round 1 about 860 SU (4 trains + 4 evals), round 2 about 490 SU (2 × 55 min train + 47 min
eval). Files: per run `config.json`, `summary.json`, `train_log.csv`, `requests.jsonl` (per-request live log) and
`eval/` (the four serve logs and summaries); `b1/` has the eval only. Reproduce:

```
GPU=h100:1 bash mini_aurora/zaratan/submit_grpo.sh                      # round 1: b1 static kl grpo grpo_sync
GPU=h100:1 ARMS="grpo grpo_sync" EXTRA="--beta 0.3" TAG=beta0.3 bash mini_aurora/zaratan/submit_grpo.sh
python -m mini_aurora.grpo.table <grpo root>
```
