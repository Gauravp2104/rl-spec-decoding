# GRPO: tuning, run order and ablations (Q&A)

Plain-language answers about Phases 2–3 of [`../grpo/PLAN.md`](../grpo/PLAN.md). Commands use the Zaratan scripts in
[`mini_aurora/zaratan/`](../../mini_aurora/zaratan/) (`submit_grpo.sh`, `grpo_common.sh`).

## Q1. Is Phase 2 tuning used to find the right lr and β? How do we test values to pick them?

Yes. Tuning picks two settings before the real runs:

- **lr (learning rate)** is how big a step the draft takes on each update. Too big and it gets worse or unstable. Too
  small and it barely moves from B1 in 1,000 requests.
- **β (the KL anchor)** is how strongly the draft is pulled back toward the target's distribution, which is what it
  learned in pre-training. Too strong and GRPO can't change anything. Too weak and the draft can drift and get worse.

The defaults (lr 1e-5, β 0.1) are guesses that were never tested on the 1.7B model (PLAN §6).

### How to run it

1. **Smoke test first.** This is a tiny run (8 requests) that only checks the pipeline works end to end. It says
   nothing about good values.
2. **Try a few settings.** Change one setting at a time and keep the others at their defaults:
   - lr: 3e-6, 1e-5 (the default), 3e-5
   - β: 0.03, 0.1 (the default), 0.3

   Each setting is one `grpo` training run, named with a `TAG`. They're independent, so they can all run at the same time.
3. **Read the training logs, not the final test.** For each run, check four things:
   - **`tau_last_50` vs `tau_first_50`:** did live acceptance go up while it trained?
   - **`path_accepted`:** are the draft's own sampled guesses getting longer?
   - **KL anchor `acc_i` in `train_log.csv`:** is the draft still close to the target, or drifting?
   - **Stability:** grad norm, clip fraction, and whether any group is informative.
4. **Pick the winner.** That's the setting that improved the most without becoming unstable or drifting.

### Tune on the logs, not the held-out test

`submit_grpo.sh` automatically runs the held-out 100-chat eval after every training run. If lr and β are picked by
their held-out τ̄, we've tuned on the test set, and the final "GRPO beats B1" number looks better than it really is.
So submit tuning runs with `NO_EVAL=1` and choose by the training-stream metrics above:

```bash
LOCAL=1 GPU=h100:1 ARMS=grpo NO_EVAL=1 N=300 EXTRA="--lr 3e-6"   TAG=lr3e-6   bash mini_aurora/zaratan/submit_grpo.sh
LOCAL=1 GPU=h100:1 ARMS=grpo NO_EVAL=1 N=300 EXTRA="--lr 3e-5"   TAG=lr3e-5   bash mini_aurora/zaratan/submit_grpo.sh
LOCAL=1 GPU=h100:1 ARMS=grpo NO_EVAL=1 N=300 EXTRA="--beta 0.03" TAG=beta0.03 bash mini_aurora/zaratan/submit_grpo.sh
LOCAL=1 GPU=h100:1 ARMS=grpo NO_EVAL=1 N=300 EXTRA="--beta 0.3"  TAG=beta0.3  bash mini_aurora/zaratan/submit_grpo.sh
```

Also run the defaults, with no `EXTRA` and `TAG=default`, so every setting is compared against the defaults at the same
`N`. `N=300` makes each tuning run about 3× cheaper than the full 1,000 requests. Use it if 300 requests are enough to
see a trend.

## Q2. Does the Phase 3 GRPO run depend on Phase 2's results?

**Partly.** It depends on which arm:

| Arm | Depends on tuning? |
|---|---|
| `b1` | No. It's just B1, tested. |
| `static` | No. It never trains. |
| `kl` | **lr: yes.** It should use the same tuned lr so the comparison is fair. β doesn't apply, because it uses distillation only. |
| `grpo`, `grpo_sync` | **Yes, both.** Pass the winners through `EXTRA`. |
| Ablations | **Yes.** Each one is "the tuned `grpo` with one thing changed". `grpo_beta0` and `grpo_anneal` set their own β but should still use the tuned lr. |

So `b1` and `static` can start any time. Wait for tuning before launching `kl`, `grpo`, `grpo_sync` and the ablations,
then pass the tuned values to every training arm, for example `EXTRA="--lr 3e-6 --beta 0.1"`.

One thing to watch: `EXTRA` is added after each arm's own settings. Putting `--beta` in `EXTRA` when submitting `kl`
would override `kl`'s `--beta 1`, so submit `kl` with only the lr in `EXTRA`.

## Q3. Do we run the ablations after the GRPO run?

**In principle they can run in parallel**, because each ablation is its own separate run starting from B1. Nothing in
the scripts forces an order.

**In practice, run them after the main `grpo` run has finished and looks good.** An ablation answers "*how much does
this piece of GRPO matter?*", which we measure by removing it and seeing how much worse things get. That question only
makes sense once we know the full `grpo` actually beats `b1` and `kl`. If it doesn't, we'd fix the method first, and
any ablations already run would be wasted compute (about 6 runs × 2–3 hours).

### Suggested order

1. **Phase 2:** smoke test, then the lr/β tuning runs (training logs only).
2. **Phase 3a, main arms:** `b1`, `static`, `kl`, `grpo` and `grpo_sync`, with the tuned values.
3. Check the results. Does `grpo` beat `b1` and `kl`?
4. If it does, **Phase 3b:** the ablations (`grpo_g4`, `grpo_beta0`, `grpo_anneal`, `grpo_nofilt`, `grpo_shaped`,
   `grpo_nounion`), plus the domain-shift runs (`static`, `kl`, `grpo` on `STREAM=domain_shift`).
5. **Phase 4:** collect everything with `python -m mini_aurora.grpo.table` and add bootstrap confidence intervals.
