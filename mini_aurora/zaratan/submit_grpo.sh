#!/usr/bin/env bash
# Submit GRPO arms from B1 as dependent jobs: train (online loop over $STREAM) ──afterok──> eval (held-out, B1 harness).
# Run from a login node after grpo_prepare.sh:
#
#   SMOKE=1 ARMS=grpo bash mini_aurora/zaratan/submit_grpo.sh     # 8 requests, 32 tokens, 5 eval requests
#   bash mini_aurora/zaratan/submit_grpo.sh                       # main arms: b1 static kl grpo grpo_sync
#   ARMS="grpo_g4 grpo_beta0 grpo_anneal grpo_nofilt grpo_shaped grpo_nounion" bash mini_aurora/zaratan/submit_grpo.sh
#   STREAM=domain_shift N= ARMS="static kl grpo" bash mini_aurora/zaratan/submit_grpo.sh   # whole shift stream
#   N= ARMS="kl2 kl_grpo" EXTRA="--temperature 0.7" bash mini_aurora/zaratan/submit_grpo.sh  # GRPO-03, from the kl draft
#
# Options (environment):
#   ARMS="..."       arms to run (grpo_common.sh arm_args; "b1" = evaluate B1 itself, no training)
#   STREAM, N        training stream and request count (grpo_common.sh)
#   NO_EVAL=1        train only
#   EXTRA="..."      extra loop arguments for every train job; TAG=<suffix> keeps such runs apart
#   GPU=h100:1 PART=...   other GPU type / partition (default a100:1 on gpu); DRY=1 prints the sbatch commands
set -eo pipefail
cd "$(dirname "$0")/../.."
export REPO="$PWD"
source mini_aurora/zaratan/grpo_common.sh
export SMOKE LOCAL STREAM N EXTRA TAG B1_DIR KL_DIR GRPO

ARMS="${ARMS:-b1 static kl grpo grpo_sync}"
for arm in $ARMS; do
  d=$(arm_start "$arm")
  [ -s "$d/latest.txt" ] || { echo "no starting checkpoint for $arm in $d: run grpo_prepare.sh first"; exit 1; }
done
mkdir -p "$GRPO_LOGS"

S=mini_aurora/zaratan
GPU_ARGS=()
[ -n "${GPU:-}" ] && GPU_ARGS+=(--gpus="$GPU")
[ -n "${PART:-}" ] && GPU_ARGS+=(-p "$PART")
if [ -n "${SMOKE:-}" ]; then T_TRAIN=0:30:00 T_EVAL=0:40:00; else T_TRAIN=8:00:00 T_EVAL=4:00:00; fi

submit() {  # walltime after-jobid sbatch-args...
  local t=$1 after=$2; shift 2
  local cmd=(sbatch --parsable -t "$t" -o "$GRPO_LOGS/%x-%j.out" "${GPU_ARGS[@]}" ${after:+--dependency=afterok:$after} "$@")
  if [ -n "${DRY:-}" ]; then echo "${cmd[*]}" >&2; echo "DRY$RANDOM"; else "${cmd[@]}"; fi
}

for arm in $ARMS; do
  if [ "$arm" = b1 ]; then
    j=$(submit "$T_EVAL" "" -J "grpo-eval-b1$SFX" --export="ALL,NAME=b1$SFX,DRAFT=$B1_DIR" "$S/grpo_eval.sbatch")
    echo "eval   $j  (b1, same-session baseline)"
    continue
  fi
  arm_args "$arm" >/dev/null || { echo "unknown arm $arm"; exit 1; }
  run="${arm}_${STREAM}$SFX${TAG:+_$TAG}"
  t=$(submit "$T_TRAIN" "" -J "grpo-$arm$SFX" --export="ALL,ARM=$arm" "$S/grpo_train.sbatch")
  echo "train  $t  ($arm on $STREAM -> $GRPO/$run)"
  if [ -z "${NO_EVAL:-}" ] && [ "$arm" != static ]; then   # static never changes B1: its eval is b1's
    e=$(submit "$T_EVAL" "$t" -J "grpo-eval-$arm$SFX" --export="ALL,NAME=$run,DRAFT=$GRPO/$run/checkpoints" \
      "$S/grpo_eval.sbatch")
    echo "eval   $e  ($run)"
  fi
done
