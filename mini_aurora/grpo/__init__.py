"""Phase 2: off-policy GRPO for online speculative decoding, starting from the PT-02 B1 draft.

The proposal's objective (``docs/MSAI635_project_proposal_Group2.pdf`` §2, §4) on top of the Phase 1 online loop:

- ``rollout``: the server drafts ``group`` (G) independent chains of depth K from the served draft (the behavior
  policy), merges them into one prefix tree, optionally adds the deterministic baseline tree (K / top-k / beam), and
  verifies everything in one target pass. Greedy verification over any tree is lossless, so output never changes;
  each sampled path's accepted length L_j comes from the same target argmaxes, at no extra cost.
- ``reward``: Eq. (1), ``R = L - λ κ (K - L) + η 1[L = K]``, and group-normalized advantages over the G paths.
- ``logprob``: the trainer recomputes log π_θ of every sampled token from the request's stored target states with
  one full-sequence draft pass plus single-position unrolls (the draft's TTT attention makes this exact).
- ``loss``: Eq. (3), clipped surrogate with a truncated importance weight for stale traces, and the staleness filter.
- ``trainer``: GRPO term + β × Aurora's forward-KL loss (the dense anchor), β annealed.
- ``loop``: the BP-06 online loop (sync / async, sample pool, versioned hot-swap) with GRPO serving and training.

Plan and arms: ``docs/grpo/PLAN.md``. Zaratan jobs: ``mini_aurora/zaratan/grpo_*.sbatch``.
"""

B1_RELEASE = "pt02-b1-v1"
B1_STEP = 13736  # B1's checkpoint step: the version GRPO starts counting from
BASELINE_TREE = (6, 3, 8)  # depth, top-k, beam: B1's GRPO baseline (τ̄ 1.702 on held-out chat, release notes)
