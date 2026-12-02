# Off-policy GRPO from B1

Code: [`mini_aurora/grpo/`](../../mini_aurora/grpo/). Jobs: `mini_aurora/zaratan/grpo_*`. Proposal:
[§2–§5](../MSAI635_project_proposal_Group2.pdf). Starting draft: **B1** (PT-02, release
[`pt02-b1-v1`](https://github.com/Gauravp2104/rl-spec-decoding/releases/tag/pt02-b1-v1)), a Qwen3-1.7B EAGLE-3
draft trained on 27,475 self-distilled conversations.

## Phases

| # | phase | description | status |
|---|---|---|---|
| 1 | **Train a strong baseline draft** | Pre-train the Qwen3-1.7B EAGLE-3 draft B1 on 27K self-distilled conversations, then fix its 6/3/8-tree τ̄ (1.702) as the bar to beat. | done (PT-02) |
| 2 | **Setup, smoke test and tuning** | Fetch B1, pass `test_grpo.py`, run a Zaratan smoke job, then tune lr and β on the `grpo` arm. | next |
| 3 | **Online GRPO runs** | Serve and train together: sampled tree paths give accepted-length rewards. Run the main arms, the ablations and the domain-shift stream. | pending |
| 4 | **Evaluation** | Score every draft on the 100 held-out chats (6/3/8 tree, chain K = 3, code/math) with bootstrap CIs and lossless checks. | pending |

Serving and training are one online loop (§2), not separate collect-then-train steps: each served request's sampled
paths and their accepted lengths are the GRPO rollouts and rewards, and the trainer hot-swaps updated weights back
into the server. Phase 3 is a set of arms (§3), not one final run, because the result is only meaningful against
`b1`, `static` and `kl`.

## 1. Baseline to beat

B1 on the 100 held-out chat requests (`chat-00900` … `chat-00999`), greedy, 128 new tokens, fp32, H100, all lossless:

| setting | τ̄ | α1 / α2 / … | tok/s |
|---|---|---|---|
| tree K = 6, top-k 3, beam 8 (**GRPO baseline**) | **1.702** | 0.685 / 0.460 / 0.288 / 0.156 / 0.079 / 0.034 | 42.9 |
| chain K = 3 | 0.970 | 0.543 / 0.281 / 0.146 | 103.2 |

K = 6 is right for B1. PT-03 found that depth doesn't help the 1.7B drafts A0 / A1 (α4 ≤ 0.024), but B1's α4–α6 are
far higher. The `b1` arm below re-measures these numbers on the same node type as the GRPO runs.

## 2. Method (as implemented)

| piece | proposal | implementation |
|---|---|---|
| rollouts / groups | G root-to-leaf paths of a draft tree, verified in one pass | `rollout.sample_paths`: G independent chains of depth K sampled from the served draft at temperature T. The shared first step is drawn G times with replacement, and the behavior log-prob of every token is kept. `merge_paths` turns them into a prefix tree, and with `union` the deterministic 6/3/8 tree is added. One verify pass, `walk_greedy` commits (lossless), and `path_accepted` gives each path's L_j |
| reward | Eq. 1: `L − λκ(K − L) + η·1[L = K]` | `reward.RewardConfig` (defaults λ = η = 0: the reward is L) |
| advantage | `(R_j − mean R) / (std R + ε)` per group | `reward.group_advantages`. Zero-variance groups carry no signal and are left out of the average |
| token mask | no reward gradient after the first rejection | `reward.token_mask`: guesses 1..L_j + 1 |
| log π_θ | — | `logprob.path_logprobs`: one causal draft pass over the request plus K − 1 single-position TTT steps for all R × G paths. It is exact; the test asserts it matches the behavior log-probs |
| objective | Eq. 3: clipped ratio, truncated IS weight w = min(ρ, c̄), staleness filter Δ > Δmax | `loss`: decoupled form `w · min(rÂ, clip(r)Â)` with `w = min(π_old/μ, c̄)` and `r = π_θ/π_old`. That is Eq. 3's ratio π_θ/μ factorized, so staleness re-weights and the clip bounds one update. Traces with Δ > Δmax are dropped |
| KL anchor | Aurora's forward-KL loss, β annealed | `trainer`: `+ β · Σ_i 0.8^i ploss_i` on the same requests (BP-04 / BP-06's TTT loss), β linear from `--beta` to `--beta-min` over `--beta-anneal-steps` |
| async serving / training | server never blocks, trainer pulls traces, publishes weights | BP-06's `OnlineLoop` (pool with backpressure, pending-weights slot, hot-swap between requests, sync or async). The GRPO loop subclasses it |

Serving during training uses the union tree, so the live τ̄ is never below the 6/3/8 baseline on the same weights.
Exploration costs verify width (about 2× the nodes), not acceptance. `--no-union` serves the samples alone.

## 3. Arms

All arms start from B1. They train on a stream with the 100 held-out chat requests removed, then are evaluated
on those 100 requests with B1's harness (`grpo_eval.sbatch`: 6/3/8 tree, chain K = 3, and code / math, all with `--check`).

| arm | what | loop arguments |
|---|---|---|
| `b1` | B1, no run: the same-session baseline | – (eval only) |
| `static` | same serving as GRPO, no updates: live-τ̄ reference | `--pg-coef 0 --beta 0` |
| `kl` | Aurora: forward-KL only, same serving | `--pg-coef 0 --beta 1` |
| **`grpo`** | off-policy GRPO, async | defaults: G 8, T 1.0, β 0.1, ε 0.2, c̄ 2, Δmax 4, lr 1e-5, 8 traces / step, publish every step |
| `grpo_sync` | on-policy reference (Δ ≈ 0) | `--mode sync --sync-every 1` |
| ablations | group size, KL anchor, β anneal, no filter / truncation, reward shaping, no union | `grpo_g4`, `grpo_beta0`, `grpo_anneal`, `grpo_nofilt`, `grpo_shaped`, `grpo_nounion` (`grpo_common.sh`) |

Streams: `mixed` (default, first 1,000 requests) for the main table, then `domain_shift` (whole stream) for
`static` / `kl` / `grpo`, the proposal's adaptation claim (τ̄ over request index, AUC after the shift).

## 4. Metrics

- **Held-out τ̄ at 6/3/8** (headline): compare against `b1`, with a 2,000-sample bootstrap CI over requests (PT-01 / PT-03 method;
  `mini_aurora.eval.bootstrap`, reported by `grpo.table` as `tree_ci`).
- Live τ̄ over the stream (first / last 50, per window), the sampled paths' mean accepted length (`path_accepted`, what the policy itself
  achieves), α_i, tok/s, and losslessness (`--check` on every eval serve).
- Training diagnostics in `train_log.csv`: reward, informative-group fraction, IS weight / truncation / clip fractions,
  staleness Δ and drops, the KL anchor's acc_i, grad norm.

Success: held-out τ̄ above `b1` and `kl` with non-overlapping CIs, still 100/100 lossless; faster recovery than `kl`
after the domain shift.

## 5. Running

```bash
# local (Mac, Qwen3-0.6B + BP-04 draft as a stand-in for B1): tests, then a smoke run
python -m pytest -q mini_aurora/tests/test_grpo.py
python -m mini_aurora.grpo.loop --draft outputs/baseline/checkpoints_8ep --out outputs/grpo/dev -n 6 \
  --max-new-tokens 32 --batch-size 1 --accumulation 2 --check

# Zaratan (login node): B1 + checks, smoke, then the main arms and the ablations
bash mini_aurora/zaratan/grpo_prepare.sh
SMOKE=1 ARMS="b1 grpo" bash mini_aurora/zaratan/submit_grpo.sh
GPU=h100:1 bash mini_aurora/zaratan/submit_grpo.sh                       # b1 static kl grpo grpo_sync on mixed
GPU=h100:1 ARMS="grpo_g4 grpo_beta0 grpo_anneal grpo_nofilt grpo_shaped grpo_nounion" bash mini_aurora/zaratan/submit_grpo.sh
GPU=h100:1 STREAM=domain_shift N= ARMS="static kl grpo" bash mini_aurora/zaratan/submit_grpo.sh
python -m mini_aurora.grpo.table ~/scratch.msai635/rl-spec-decoding/grpo  # (LOCAL=1: ~/rl-work/grpo)
```

Cost estimate (H100, 1,000 requests × 128 tokens): about 4–5 s per request with the union tree, plus about 1 s per GRPO step
every 8 requests, so about 1.5–2 h per arm. Evaluation takes about 1 h per draft.

## 6. Open choices / caveats

- **lr and β are untested at 1.7B.** The smoke run only shows that the pieces work. Tune them on `grpo` with `EXTRA`
  / `TAG`, e.g. `EXTRA="--lr 3e-6" TAG=lr3e-6`.
- **The behavior temperature T = 1 trades exploration for path acceptance.** The served τ̄ is protected by the union tree,
  but a low T gives near-duplicate paths and flat groups (see `informative` in the log).
- **Single seed.** The CIs are over requests, not over training seeds.
- **This is not the proposal's SGLang / FSDP2 stack.** It is the same mini-Aurora HF loop (BP-06) the draft was built on, bs = 1 and greedy
  verification, so every result is lossless by construction.
