#!/usr/bin/env bash
# Free disk before the GRPO runs (Zaratan login node). Dry run by default: prints what would go and its size.
#   bash mini_aurora/zaratan/grpo_cleanup.sh            # dry run
#   bash mini_aurora/zaratan/grpo_cleanup.sh --yes      # delete
#   CACHES=1 bash mini_aurora/zaratan/grpo_cleanup.sh --yes   # also pip / uv caches in ~/.cache
#
# Looks at both PT-02 roots (course scratch and LOCAL=1's ~/rl-work/pt02). KEEPS what GRPO or the write-up needs:
#   - B1's final checkpoint (b1/checkpoints/latest.txt + that step's .pt/.json): GRPO's B1_DIR
#   - b1/eval/, b1/logs/, every small *.json / *.csv / *.txt in b1/ (results, timings, train log)
#   - ~/rl-work/{venv,repo,hf} (env, code + data/streams, Qwen3-1.7B), BP-09 outputs (not touched), $GRPO
# DELETES (all reproducible or published):
#   - b1/dump_self, b1/dump_sharegpt_heldout        feature dumps (up to ~240 GB; pt02_dump rebuilds them)
#   - b1/regen, b1/chat_27k_self_1p7b.jsonl*        regenerated pool (in release pt02-b1-v1)
#   - b1/checkpoints/draft_step*.{pt,json} except the latest
#   - b1/release                                    staged release (published as pt02-b1-v1)
#   - b1_smoke/                                     PT-02 smoke run
#   - text/                                         PT-02 text pools / parts (pt02_prepare.sh rebuilds them)
#   - a1/                                           A1 checkpoint (release pt01-a1-v1)
set -eo pipefail
YES=""; [ "${1:-}" = "--yes" ] && YES=1

if command -v squeue >/dev/null && [ -n "$(squeue -h -u "$USER" 2>/dev/null)" ]; then
  echo "you have jobs queued or running (squeue -u $USER); a PT-02 / GRPO job may be reading these files."
  [ -n "$YES" ] && [ -z "${FORCE:-}" ] && { echo "refusing to delete; rerun with FORCE=1 if they are unrelated"; exit 1; }
fi

ROOTS=()
for r in "$HOME/scratch.msai635/rl-spec-decoding/pt02" "${WORK:-$HOME/rl-work}/pt02" ${PT02:+"$PT02"}; do
  [ -d "$r" ] && [[ " ${ROOTS[*]} " != *" $r "* ]] && ROOTS+=("$r")
done
[ ${#ROOTS[@]} -gt 0 ] || { echo "no PT-02 directory found (looked in course scratch and ~/rl-work/pt02)"; exit 0; }

targets=()
add() { for p in "$@"; do [ -e "$p" ] && targets+=("$p"); done; return 0; }
b1_kept=""
for r in "${ROOTS[@]}"; do
  ck="$r/b1/checkpoints"
  if [ -s "$ck/latest.txt" ]; then
    keep=$(printf 'draft_step%06d' "$(cat "$ck/latest.txt")")
    if [ -s "$ck/$keep.pt" ]; then
      b1_kept="$ck/$keep.pt"
      for f in "$ck"/draft_step*.pt "$ck"/draft_step*.json; do
        [[ "$(basename "$f")" == "$keep".* ]] || add "$f"
      done
    else
      echo "warning: $ck/latest.txt names $keep.pt, which is missing; leaving $ck alone"
    fi
  fi
  add "$r/b1/dump_self" "$r/b1/dump_sharegpt_heldout" "$r/b1/regen" "$r/b1/release" "$r/b1_smoke" "$r/text" "$r/a1"
  for f in "$r"/b1/chat_27k_self_1p7b.jsonl*; do add "$f"; done
done
if [ -n "${CACHES:-}" ]; then add "$HOME/.cache/pip" "$HOME/.cache/uv"; fi

echo "PT-02 roots: ${ROOTS[*]}"
echo "B1 kept:     ${b1_kept:-none found here (grpo_prepare.sh will download release pt02-b1-v1 into \$GRPO/b1)}"
if [ ${#targets[@]} -eq 0 ]; then echo "nothing to delete"; exit 0; fi
echo "to delete:"
du -sh "${targets[@]}" 2>/dev/null | sed 's/^/  /'
echo "  total: $(du -sch "${targets[@]}" 2>/dev/null | tail -1 | cut -f1)"

if [ -z "$YES" ]; then echo "dry run; pass --yes to delete"; exit 0; fi
rm -rf -- "${targets[@]}"
echo "deleted. remaining:"
du -sh "${ROOTS[@]}" 2>/dev/null | sed 's/^/  /'
command -v beegfs-ctl >/dev/null && beegfs-ctl --getquota --uid "$USER" 2>/dev/null | tail -3 || true
