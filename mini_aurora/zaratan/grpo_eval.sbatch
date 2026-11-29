#!/bin/bash
#SBATCH --job-name=grpo-eval
#SBATCH -A msai635-class
#SBATCH --partition=gpu
#SBATCH --gpus=a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH -t 4:00:00
#SBATCH --output=slurm-%x-%j.out
# Serve-only evaluation of one draft on B1's harness (PT-02 eval, same 100 held-out chat requests, --check):
#   sbatch --export=ALL,NAME=grpo_mixed,DRAFT=<checkpoint dir> mini_aurora/zaratan/grpo_eval.sbatch
#   NAME=b1 DRAFT=$B1_DIR reproduces B1's release numbers on the same node type (the same-session baseline)
# Writes $GRPO/eval/<NAME>/:
#   serve_heldout_k6_topk3_beam8.*  the GRPO baseline tree ($GRPO_TREE), held-out chat: the headline number
#   serve_heldout.*                 chain K = 3, held-out chat
#   serve_{code,math}.*             chain K = 3, first 100 code / math stream rows
#   summary.json                    τ̄ / α_i / tok/s / lossless per serve (read by mini_aurora.grpo.table)
set -eo pipefail
source "${REPO:-$SLURM_SUBMIT_DIR}/mini_aurora/zaratan/grpo_common.sh"
job_header
: "${NAME:?set NAME}" "${DRAFT:?set DRAFT (checkpoint directory with latest.txt)}"
OUT="$GRPO/eval/$NAME"
mkdir -p "$OUT"
echo "draft $DRAFT/$(printf 'draft_step%06d.pt' "$(cat "$DRAFT/latest.txt")") -> $OUT"

serve() {  # tag serve-args...
  local tag=$1; shift
  rm -f "$OUT/serve_$tag.jsonl"   # --log appends
  python -m mini_aurora.server.serve -n "$N_EVAL" --check --draft "$DRAFT" --log "$OUT/serve_$tag.jsonl" "$@" \
    | tee "$OUT/serve_$tag.txt"
}
t0=$(date +%s)
serve "heldout_k${TREE_K}_topk${TREE_TOPK}_beam${TREE_BEAM}" --heldout -k "$TREE_K" --tree-topk "$TREE_TOPK" --tree-beam "$TREE_BEAM"
serve heldout --heldout
serve code --domain code
serve math --domain math
t1=$(date +%s)
python - "$OUT" <<'PY'
import json
import sys
from pathlib import Path
from mini_aurora.server.serve import summarize

out = Path(sys.argv[1])
summary = {}
for p in sorted(out.glob("serve_*.jsonl")):
    records = [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
    summary[p.stem.removeprefix("serve_")] = {"k": records[0]["k"], **summarize(records)["all"]}
(out / "summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
PY
echo "{\"draft\": \"$DRAFT\", \"serve_s\": $((t1-t0)), \"n\": $N_EVAL, \"tree\": \"$GRPO_TREE\"," \
  "\"commit\": \"$(git -C "$REPO" rev-parse HEAD)\"}" | tee "$OUT/timings.json"
job_footer
