#!/bin/bash
# run_dist2_recall32k.sh - 2026-12-31 15:50: after 0/10 at a 100k haystack, measure the
# same 5 needles x 3 depths at 32k (haystack_ids_32k.npy, needles text-verified) to see
# whether recall exists at all on roll-DIST2-100M/final.pt or is zero at every distance.
# Eval only, read-only. Output: lens/runs/DIST2-RECALL32K.{txt,json}.
set -uo pipefail
export PATH="/usr/local/bin:/usr/bin:/bin:$HOME/.local/bin"
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
PY=/home/yahya/hermes-env/bin/python
nice -n 19 ionice -c 3 "$PY" -u lens/scripts/eval_dist2_haystack100k.py \
  --haystack 32k --tokens 32000 --out lens/runs/DIST2-RECALL32K \
  > lens/runs/dist2_recall32k.log 2>&1
RC=$?
echo "dist2_recall32k rc=$RC"
[ "$RC" -eq 0 ] && echo "OUTCOME: DIST2_RECALL32K_DONE"
exit "$RC"
