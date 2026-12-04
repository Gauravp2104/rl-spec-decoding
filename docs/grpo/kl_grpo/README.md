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
