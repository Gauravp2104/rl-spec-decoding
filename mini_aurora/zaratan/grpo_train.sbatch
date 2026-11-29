#!/bin/bash
#SBATCH --job-name=grpo-train
#SBATCH -A msai635-class
#SBATCH --partition=gpu
#SBATCH --gpus=a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH -t 8:00:00
#SBATCH --output=slurm-%x-%j.out
# One GRPO arm over one stream, starting from B1 (submit_grpo.sh does this):
#   sbatch --export=ALL,ARM=grpo mini_aurora/zaratan/grpo_train.sbatch
# Writes $GRPO/<ARM>_<STREAM>/: requests.jsonl, train_log.csv, config.json, summary.json, checkpoints/ (final draft).
# EXTRA="..." appends loop arguments (e.g. EXTRA="--lr 3e-6"); TAG=<suffix> is appended to the run directory.
set -eo pipefail
source "${REPO:-$SLURM_SUBMIT_DIR}/mini_aurora/zaratan/grpo_common.sh"
job_header
: "${ARM:?set ARM (one of: $ARMS_ALL)}"
args=$(arm_args "$ARM") || { echo "unknown ARM $ARM"; exit 1; }
OUT="$GRPO/${ARM}_${STREAM}$SFX${TAG:+_$TAG}"
echo "arm $ARM ($args) stream $STREAM n=$N from $B1_DIR -> $OUT"

# shellcheck disable=SC2086  # $args / $EXTRA are word lists
python -m mini_aurora.grpo.loop --draft "$B1_DIR" --out "$OUT" --overwrite --stream "data/streams/$STREAM.jsonl" \
  ${N:+-n "$N"} --max-new-tokens "$MAX_NEW" -k "$TREE_K" --union-topk "$TREE_TOPK" --union-beam "$TREE_BEAM" \
  --seed "$SEED" --quiet $args ${EXTRA:-}
job_footer
