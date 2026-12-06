# GRPO-03: reward on top of the KL draft (the last run)

**Question.** Does the accepted-length reward add anything once the forward-KL term is at full strength?

In GRPO-02 (`../main_arms/`) every GRPO arm started from B1 with a *weaker* KL term than the `kl` arm (β 0.1–0.3 vs 1.0).
Held-out τ̄ rose with β (0.03 → 1.699, 0.1 → 1.712, 0.3 → 1.735, `kl` 1.741), so that comparison could not show
what the reward adds. GRPO-03 starts both arms from the `kl` draft and keeps β = 1:

| arm | start | data | loss | why |
|---|---|---|---|---|
| `kl2` | `kl` draft (release `grpo02-kl-v1`, step 13861) | `mixed`, rows 1,001–2,900 (`--skip 1000`, `N=` = rest) | KL only (`--pg-coef 0 --beta 1`) | control: "more KL training on new data" |
| `kl_grpo` | same | same | reward + KL (`--pg-coef 1 --beta 1`) | the test |

Everything else is the GRPO-02 default (G 8, ε 0.2, c̄ 2, Δmax 4, lr 1e-5, 8 traces / step, union 6/3/8 tree,
seed 0). The two arms differ only in the reward term, plus the behavior temperature T, which only changes the sampled
paths, not the KL loss.

- **New data.** `--skip 1000` counts rows after removing the 100 held-out chats, so it starts exactly where GRPO-02's
  `-n 1000` stopped: 1,900 unseen requests (584 chat / 669 code / 647 math), about 237 steps, 0 overlap with `kl`'s data.
- **Reward = accepted length** (λ = η = 0). With sampled paths averaging L ≈ 1.1, the full-path bonus η almost never
  fires, and the waste penalty κ trades acceptance for compute, which works against τ̄.
- **The temperature is what matters.** At T = 1.0, ~40% of groups are flat (no signal) and the sampled paths are far
  from the eval's top-k tree. A lower T makes paths look like the tree and get accepted for longer, but too low makes
  groups flat. The pilot picks T.

## Steps (Zaratan login node)

```bash
cd ~/rl-work/repo && git fetch && git switch grpo/03-kl-grpo && git pull
bash mini_aurora/zaratan/grpo_prepare.sh             # also fetches + checks the kl draft into $GRPO/kl_release

# 1. Pilot (train only, 200 requests, ~10–15 min each): pick T
for T in 1.0 0.7; do
  GPU=h100:1 N=200 NO_EVAL=1 ARMS=kl_grpo EXTRA="--temperature $T" TAG=pilot_t$T bash mini_aurora/zaratan/submit_grpo.sh
done
#    then compare the two train_log.csv files (mean over all steps):
python - <<'PY'
import csv, os
root = os.path.expanduser("~/scratch.msai635/rl-spec-decoding/grpo")
for T in ("1.0", "0.7"):
    rows = list(csv.DictReader(open(f"{root}/kl_grpo_mixed_pilot_t{T}/train_log.csv")))
    m = lambda k: sum(float(r[k]) for r in rows) / len(rows)
    print(f"T {T}: path_accepted {m('path_accepted'):.3f}  informative {m('informative'):.3f}  steps {len(rows)}")
PY
#    Pick the T with higher path_accepted as long as informative >= 0.5. If 0.7 is below 0.5, use 0.85.

# 2. Main runs (both arms, train ~1 h 40 min + eval ~47 min each); T_PICK from the pilot
GPU=h100:1 N= ARMS="kl2 kl_grpo" EXTRA="--temperature $T_PICK" bash mini_aurora/zaratan/submit_grpo.sh
#    (EXTRA also goes to kl2: T only changes its served sample paths, not its KL-only loss, so serving stays identical.)

# 3. Results
G=~/scratch.msai635/rl-spec-decoding/grpo
python -m mini_aurora.grpo.table $G
TREE=serve_heldout_k6_topk3_beam8.jsonl
python -m mini_aurora.eval.bootstrap --paired $G/eval/kl2_mixed/$TREE  $G/eval/kl_grpo_mixed/$TREE   # headline
python -m mini_aurora.eval.bootstrap --paired $G/eval/kl_mixed/$TREE   $G/eval/kl_grpo_mixed/$TREE   # vs kl (GRPO-02)
python -m mini_aurora.eval.bootstrap --paired $G/eval/b1/$TREE         $G/eval/kl_grpo_mixed/$TREE   # vs B1
#    same for serve_code.jsonl / serve_math.jsonl / serve_heldout.jsonl (chain)
```

If `$G/eval/kl_mixed` was cleaned up, the `kl` serve logs are in release `grpo02-kl-v1`
(`gh release download grpo02-kl-v1 -p 'serve_*.jsonl'`).

## Reading the result

- **Headline:** Δτ̄ = `kl_grpo` − `kl2` on the held-out 6/3/8 tree, with the **paired** 95% CI (`--paired`: both drafts
  served the same 100 requests, so shared request difficulty cancels and the CI is much tighter than two separate ones).
- **Success:** the paired CI is above 0, and the run is still 400/400 lossless.
- **CI contains 0:** a clean negative result. With the KL term at full strength, the accepted-length reward adds nothing
  measurable at this scale (1 seed, 1,900 requests, 100 held-out).
- Also report: `kl2` vs `kl` (does more KL training still help?), code / math, and `informative` / `path_accepted` / reward
  over training from `train_log.csv`.

Cost: pilot about 0.5 H100-h; main runs 2 × (≈ 100 min train + 47 min eval) ≈ 5 H100-h. In total about 780 SU.

## Results (2026-12-05)

Run on Zaratan H100s from the `kl` release as above, seed 0. The pilot picked **T = 0.7**: mean `path_accepted`
1.301 vs 1.081 at T 1.0, `informative` 0.553 (above the 0.5 floor). Main runs: 1,900 requests, 237 steps each,
about 87 min train + 21 min eval per arm. Evaluated with `grpo_eval.sbatch` on B1's harness; `b1` and `kl` rows
are the GRPO-02 serves in `../main_arms/` (same 100 requests, so they pair).

| run | start | loss | held-out tree τ̄ (95% CI) | chain | code | math | lossless | tree tok/s |
|---|---|---|---|---|---|---|---|---|
| `b1` | – | – | 1.702 (1.610–1.797) | 0.970 | 1.400 | 1.369 | 400/400 | 42.8 |
| `kl` (GRPO-02) | B1 | KL, β 1 | 1.741 (1.640–1.842) | 0.986 | 1.591 | 1.552 | 400/400 | 42.6 |
| `kl2` | `kl` | KL only, β 1 | 1.737 (1.636–1.836) | 1.000 | 1.593 | 1.598 | 400/400 | 41.9 |
| `kl_grpo` | `kl` | reward + KL, β 1, T 0.7 | 1.753 (1.652–1.855) | 0.993 | 1.608 | 1.593 | 400/400 | 43.4 |

Paired differences (`bootstrap --paired`, 2,000 resamples over the same 100 requests):

| Δτ̄ (B − A) | held-out tree | held-out chain | code | math |
|---|---|---|---|---|
| **`kl_grpo` − `kl2`** (headline) | **+0.016 (+0.002 to +0.030)** | −0.006 (−0.014 to +0.002) | +0.015 (+0.003 to +0.026) | −0.005 (−0.019 to +0.008) |
| `kl2` − `kl` | −0.004 (−0.025 to +0.018) | +0.014 (+0.001 to +0.027) | +0.002 (−0.015 to +0.020) | +0.047 (+0.029 to +0.065) |
| `kl_grpo` − `kl` | +0.011 (−0.008 to +0.033) | +0.008 (−0.004 to +0.020) | +0.017 (+0.000 to +0.035) | +0.042 (+0.022 to +0.061) |
| `kl_grpo` − `b1` | +0.051 (+0.029 to +0.074) | +0.023 (+0.010 to +0.036) | +0.208 (+0.185 to +0.233) | +0.224 (+0.199 to +0.250) |

Live numbers on the training stream (`summary.json`, `train_log.csv`):

| run | live τ̄ | first 50 | last 50 | chat | code | math | sampled-path L | informative | grad norm | stale drops | Δ mean | train wall |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `kl2` | 2.438 | 2.380 | 2.590 | 1.871 | 2.761 | 2.741 | 1.400 | 0.569 | 10.4 | 0 | 0.0 | 87 min |
| `kl_grpo` | 2.440 | 2.384 | 2.580 | 1.866 | 2.762 | 2.753 | 1.427 | 0.552 | 14.8 | 0 | 0.0 | 88 min |

- **The reward adds a small, measurable gain on the held-out tree.** `kl_grpo` − `kl2` = +0.016 with a paired CI
  that excludes 0 (+0.002 to +0.030): the success condition, but about 1% of τ̄, and the unpaired CIs overlap
  almost fully. Code agrees (+0.015, CI above 0); the K 3 chain and math do not move.
- **More KL training on new data adds nothing on held-out chat.** `kl2` − `kl` is −0.004 on the tree (CI contains 0);
  it does help math (+0.047) and slightly the chain (+0.014).
- **Both arms beat B1 clearly once paired:** +0.035 (`kl2`) and +0.051 (`kl_grpo`) on the tree, where the separate
  CIs all contain 1.702. Shared request difficulty dominates the unpaired interval.
- **Training:** both loops ran on-policy (Δ = 0, IS weight 1.0, no drops, no skipped steps). The reward term shows
  up as the higher sampled-path L (1.43 vs 1.40) and grad norm (14.8 vs 10.4); `pg_loss` prints 0.000 because
  with ratio 1 the group-normalized advantages average to 0 (the gradient is not 0). Reward moves 1.30 → 1.35
  over training in `kl_grpo` and stays at 1.30 in `kl2`.
- **Lossless:** 800 / 800 serves match target-only decoding.

Files: `kl2/`, `kl_grpo/` with `config.json`, `summary.json`, `train_log.csv`, `requests.jsonl` and `eval/`;
`pilot_t1.0/`, `pilot_t0.7/` with `config.json`, `summary.json`, `train_log.csv` (no eval). Checkpoints: releases
`grpo03-kl-grpo-v1` (`kl_grpo`) and `grpo03-kl2-v1` (`kl2`), both step 14098, with their logs and `SHA256SUMS`.
Cost: pilots 2 × 10 min, main 2 × (87 + 21) min, about 3.3 H100-h ≈ 480 SU.
