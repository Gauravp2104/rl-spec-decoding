# GRPO (Phase 2) shared settings, sourced by grpo_prepare.sh, submit_grpo.sh and every grpo_*.sbatch (not run directly).
# Reuses pt02_common.sh for the environment (venv, HF cache, LOCAL mode, Qwen3-1.7B target and draft config), then adds
# the GRPO paths and the arm table. Override anything in the environment before submitting.
#
#   B1_DIR   B1 checkpoint dir (latest.txt): PT-02's own output if it is still there, else release pt02-b1-v1
#   GRPO     run root: one directory per arm and stream, with eval/ inside
#   STREAM   mixed | ordered | domain_shift (data/streams/<STREAM>.jsonl)
#   N        requests per run (empty = the whole stream minus the 100 held-out chat requests)

source "${REPO:-${SLURM_SUBMIT_DIR:-$HOME/rl-work/repo}}/mini_aurora/zaratan/pt02_common.sh"

if [ -n "$LOCAL" ]; then GRPO="${GRPO:-$WORK/grpo}"; else GRPO="${GRPO:-$HOME/scratch.msai635/rl-spec-decoding/grpo}"; fi
if [ -z "${B1_DIR:-}" ]; then
  if [ -s "$PT02/b1/checkpoints/latest.txt" ]; then B1_DIR="$PT02/b1/checkpoints"; else B1_DIR="$GRPO/b1"; fi
fi
# KL_DIR: the GRPO-02 `kl` arm's final draft (release grpo02-kl-v1: B1 + 125 forward-KL steps on mixed[0:1000]),
# the start of the GRPO-03 arms (kl2, kl_grpo). grpo_prepare.sh downloads it.
KL_DIR="${KL_DIR:-$GRPO/kl_release}"
STREAM="${STREAM:-mixed}"
if [ -n "${SMOKE:-}" ]; then
  N="${N-8}"; MAX_NEW="${MAX_NEW:-32}"; N_EVAL="${N_EVAL:-5}"; SFX="-smoke"
else
  N="${N-1000}"; MAX_NEW="${MAX_NEW:-128}"; N_EVAL="${N_EVAL:-100}"; SFX=""
fi
GRPO_TREE="${GRPO_TREE:-6:3:8}"   # depth:top-k:beam: B1's baseline tree (τ̄ 1.702), also the union tree while training
IFS=: read -r TREE_K TREE_TOPK TREE_BEAM <<<"$GRPO_TREE"
GRPO_LOGS="$GRPO/logs"

# Arms (docs/grpo/PLAN.md §3). Each is extra arguments to python -m mini_aurora.grpo.loop on top of the shared ones.
# b1 is not a loop run: it is B1 itself, evaluated by grpo_eval.sbatch.
arm_args() {
  case $1 in
    static)       echo "--pg-coef 0 --beta 0" ;;                         # same serving, no training (live τ̄ reference)
    kl)           echo "--pg-coef 0 --beta 1" ;;                         # Aurora: forward-KL only, same serving
    grpo)         echo "--mode async" ;;                                 # off-policy GRPO, defaults (G 8, β 0.1, Δmax 4)
    grpo_sync)    echo "--mode sync --sync-every 1" ;;                   # on-policy reference (Δ ≈ 0)
    grpo_g4)      echo "--mode async --group 4" ;;                       # group size
    grpo_beta0)   echo "--mode async --beta 0" ;;                        # no KL anchor
    grpo_anneal)  echo "--mode async --beta 0.5 --beta-anneal-steps 100" ;;  # β annealed 0.5 -> 0
    grpo_nofilt)  echo "--mode async --max-staleness -1 --is-cap 1e9" ;; # no staleness filter, no truncation
    grpo_shaped)  echo "--mode async --lam 1 --kappa 0.05 --eta 1" ;;    # Eq. 1 reward shaping
    grpo_nounion) echo "--mode async --no-union" ;;                      # verify the G samples alone
    # GRPO-03 (docs/grpo/kl_grpo/README.md): start from the kl draft, train on the mixed rows it has not seen
    # (--skip 1000 = after GRPO-02's -n 1000). kl2 is the control (more KL, no reward); kl_grpo adds the reward at
    # full KL weight. Set the behavior temperature from the pilot with EXTRA="--temperature ...".
    kl2)          echo "--pg-coef 0 --beta 1 --skip 1000" ;;
    kl_grpo)      echo "--pg-coef 1 --beta 1 --skip 1000" ;;
    *) return 1 ;;
  esac
}
ARMS_ALL="static kl grpo grpo_sync grpo_g4 grpo_beta0 grpo_anneal grpo_nofilt grpo_shaped grpo_nounion kl2 kl_grpo"

# Starting draft of an arm: the kl release for the GRPO-03 arms, B1 for everything else.
arm_start() {
  case $1 in
    kl2|kl_grpo) echo "$KL_DIR" ;;
    *) echo "$B1_DIR" ;;
  esac
}
