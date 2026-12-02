#!/usr/bin/env bash
# GRPO step 0, on a Zaratan LOGIN node (needs internet; CPU only, a few minutes). Run once, after setup_env.sh
# (and pt02_prepare.sh if LOCAL=1, which pre-downloads Qwen3-1.7B into $WORK/hf):
#   bash mini_aurora/zaratan/grpo_prepare.sh          # then: bash mini_aurora/zaratan/submit_grpo.sh
#
# 1. B1 into $B1_DIR from release pt02-b1-v1, unless B1_DIR already holds a checkpoint (e.g. PT-02's own output)
# 2. checks: streams, the BP-04 held-out pool (heldout_ids reads data/raw/chat.jsonl), Qwen3-1.7B in the HF cache
set -eo pipefail
cd "$(dirname "$0")/../.."
export REPO="$PWD" HF_HUB_OFFLINE=0
source mini_aurora/zaratan/grpo_common.sh
mkdir -p "$B1_DIR" "$GRPO_LOGS"

if [ ! -s "$B1_DIR/latest.txt" ]; then
  REL=https://github.com/Gauravp2104/rl-spec-decoding/releases/download/pt02-b1-v1
  for f in draft_step013736.pt draft_step013736.json latest.txt; do curl -fsSL -o "$B1_DIR/$f" "$REL/$f"; done
  (cd "$B1_DIR" && grep -E " (draft_step013736\.(pt|json)|latest\.txt)$" <(curl -fsSL "$REL/SHA256SUMS") | sha256sum -c -) \
    || echo "warning: could not verify B1 against the release SHA256SUMS"
fi
echo "B1: $B1_DIR/$(printf 'draft_step%06d.pt' "$(cat "$B1_DIR/latest.txt")")"

for f in data/streams/$STREAM.jsonl data/raw/chat.jsonl; do
  [ -s "$f" ] || { echo "$f missing: run setup_env.sh first"; exit 1; }
done
python -c "from huggingface_hub import snapshot_download as s; print(s('Qwen/Qwen3-1.7B', allow_patterns=['*.json','*.safetensors','*.txt']))"
python - <<'PY'
from mini_aurora.server.serve import heldout_ids
ids = heldout_ids()
assert len(ids) == 100 and "chat-00900" in ids, ids
print("held-out chat requests: 100 (excluded from GRPO training streams)")
PY
