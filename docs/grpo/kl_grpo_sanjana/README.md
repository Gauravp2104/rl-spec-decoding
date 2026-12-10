# GRPO-03: reward on top of full KL, from the `kl` draft (Phase 2)

Does the accepted-length reward add anything once the forward-KL term is at full strength? Both arms start from the
GRPO-02 `kl` draft (release `grpo02-kl-v1`, step 13861) and train on `mixed` rows 1,001–2,900 (`--skip 1000`,
1,900 requests: 584 chat / 669 code / 647 math, 237 steps), with no overlap with the start draft's data. One Zaratan
H100 per job, commit `b44ceee`, seed 0. Everything else is the `grpo_common.sh` default (G 8, ε 0.2, c̄ 2, Δmax 4,
lr 1e-5, 8 traces / step, K 6 with the 3/8 union tree). The loop runs on-policy.

| arm | loss | role |
|---|---|---|
| `kl2` | KL only (`--pg-coef 0 --beta 1`) | control: more KL training on new data |
| `kl_grpo` | reward + KL (`--pg-coef 1 --beta 1`) | the test |

## Run log (Zaratan, EST)

| job | Slurm id | start | elapsed |
|---|---|---|---|
| pilot `kl_grpo`, T 1.0, 200 requests, no eval | 24415594 | 2026-12-04 20:45 | 21:11 |
| pilot `kl_grpo`, T 0.7, 200 requests, no eval | 24415595 | 2026-12-04 21:06 | 21:03 |
| pick T (CPU), submit main runs | 24415596 | 2026-12-04 21:27 | – |
| train `kl2`, T 0.7 | 24419593 | 2026-12-04 22:10 | 1:34:55 |
| train `kl_grpo`, T 0.7 | 24419595 | 2026-12-04 22:12 | 1:33:52 |
| eval `kl2` | 24419594 | 2026-12-04 23:45 | 35:13 |
| eval `kl_grpo` | 24419596 | 2026-12-04 23:46 | 34:12 |
| results table (CPU) | 24419597 | 2026-12-05 00:21 | – |
| paired bootstrap (CPU) | 24427121 | 2026-12-05 15:30 | – |

About 5.0 H100-hours, ≈ 720 SU.

## Pilot: picking T

Rule fixed before the pilot: take the T with the higher mean `path_accepted` over all steps of `train_log.csv`, as
long as mean `informative` ≥ 0.5.

| T | path_accepted | informative | steps |
|---|---|---|---|
| 1.0 | 1.081 | 0.636 | 25 |
| **0.7** | **1.301** | **0.553** | 25 |

T 0.7 was used for both main arms. For `kl2` it only changes the sampled paths it serves, not its KL-only loss.

## Results

Evaluated with `grpo_eval.sbatch` on B1's harness:
- 100 held-out chat requests on the K 6 / top-k 3 / beam 8 tree and on the K 3 chain;
- 100 code and 100 math requests on the chain;
- all `--check`.

The `b1` and `kl` rows come from the same harness on the same 100 requests, so they pair with these runs. Their
serve logs are in releases `pt02-b1-v1` and `grpo02-kl-v1`.

| run | start | loss | held-out tree τ̄ (95% CI) | chain | code | math | lossless | tree tok/s |
|---|---|---|---|---|---|---|---|---|
| `b1` | – | – | 1.702 (1.610–1.797) | 0.970 | 1.400 | 1.369 | 400/400 | 42.8 |
| `kl` (GRPO-02) | B1 | KL, β 1 | 1.741 (1.640–1.842) | 0.986 | 1.591 | 1.552 | 400/400 | 42.6 |
| `kl2` | `kl` | KL only, β 1 | 1.737 (1.636–1.836) | 1.000 | 1.593 | 1.598 | 400/400 | 42.9 |
| `kl_grpo` | `kl` | reward + KL, β 1 | 1.753 (1.652–1.855) | 0.993 | 1.608 | 1.593 | 400/400 | 42.8 |

These are paired differences from a bootstrap over the same 100 requests. Each resample draws request ids with
replacement and recomputes both drafts' τ̄ on those requests, so the request difficulty they share cancels. Records are
paired on `request_id`, with 2,000 resamples and seed 0. The full output is in `paired.txt`.

| Δτ̄ (B − A) | held-out tree | held-out chain | code | math |
|---|---|---|---|---|
| **`kl_grpo` − `kl2`** | **+0.016 (+0.002 to +0.030)** | −0.006 (−0.014 to +0.002) | +0.015 (+0.003 to +0.026) | −0.005 (−0.019 to +0.008) |
| `kl2` − `kl` | −0.004 (−0.025 to +0.018) | +0.014 (+0.001 to +0.027) | +0.002 (−0.015 to +0.020) | +0.047 (+0.029 to +0.065) |
| `kl_grpo` − `kl` | +0.011 (−0.008 to +0.033) | +0.008 (−0.004 to +0.020) | +0.017 (+0.000 to +0.035) | +0.042 (+0.022 to +0.061) |
| `kl2` − `b1` | +0.035 (+0.015 to +0.056) | +0.029 (+0.014 to +0.044) | +0.194 (+0.170 to +0.219) | +0.229 (+0.205 to +0.253) |
| `kl_grpo` − `b1` | +0.051 (+0.029 to +0.074) | +0.023 (+0.010 to +0.036) | +0.208 (+0.185 to +0.233) | +0.224 (+0.199 to +0.250) |

The live training-stream numbers below come from `summary.json`. The informative, grad-norm and reward columns are
`train_log.csv` means; reward is shown as the mean of the first and last 25 steps.

| run | live τ̄ | first 50 | last 50 | chat | code | math | sampled-path L | informative | grad norm | reward | stale drops | Δ mean | train wall |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `kl2` | 2.438 | 2.380 | 2.590 | 1.871 | 2.761 | 2.741 | 1.400 | 0.569 | 10.4 | 1.30 → 1.30 | 0 | 0.0 | 87 min |
| `kl_grpo` | 2.440 | 2.384 | 2.580 | 1.866 | 2.762 | 2.753 | 1.427 | 0.552 | 14.8 | 1.30 → 1.35 | 0 | 0.0 | 88 min |

- **The reward adds a small gain on the held-out tree.** `kl_grpo` − `kl2` is +0.016 and its paired CI excludes 0.
  That is about 1% of τ̄, and the unpaired CIs overlap almost completely. Code agrees (+0.015, CI above 0), while the
  K 3 chain and math do not move.
- **More KL training on new data does not help held-out chat.** `kl2` − `kl` is −0.004 on the tree, with a CI that
  contains 0. It does help math (+0.047) and, slightly, the chain (+0.014).
- **Both arms beat B1 once the comparison is paired.** On the tree, `kl2` is +0.035 above B1 and `kl_grpo` is +0.051.
  Each separate CI still contains B1's 1.702.
- **Training stayed on-policy throughout.** Δ was 0, the IS weight was 1.0, and no samples were dropped and no steps
  skipped.
  - In `kl_grpo` the reward term shows up as a longer sampled-path L, a larger grad norm, and a reward that rises
    from 1.30 to 1.35.
  - `pg_loss` logs 0.000 because, at ratio 1, the group-normalised advantages average to 0. The gradient itself is
    not 0.
- **Every serve was lossless:** 800 of 800 matched target-only decoding.
- **Limits:** one seed, 1,900 training requests and 100 held-out requests.

Files:
- `pilot_t1.0/` and `pilot_t0.7/`: `config.json`, `summary.json`, `train_log.csv` and `requests.jsonl` (no eval).
- `kl2/` and `kl_grpo/`: the same four files, plus `eval/` with the serve logs, `summary.json` and `timings.json`.
- `paired.txt`: the full output of the paired bootstrap.

Checkpoints (`draft_step014098.pt`) stay on Zaratan scratch and are not committed.
