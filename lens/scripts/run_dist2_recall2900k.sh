#!/bin/bash
# run_dist2_recall2900k.sh - 2026-12-31 13:38: close the STATUS.md gap: long-range recall at
# 2.9M tokens had NOT been re-measured on the shipped roll-DIST2-100M/final.pt.
# Eval only (no training, no steering). Smoke-verified at 3k tokens (3067 tok/s ingest, 9 s).
# ~16 min ingest + 10 queries at ~3k tok/s. Output: lens/runs/DIST2-RECALL2900K.{txt,json}.
set -uo pipefail
export PATH="/usr/local/bin:/usr/bin:/bin:$HOME/.local/bin"
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
PY=/home/yahya/hermes-env/bin/python
nice -n 19 ionice -c 3 "$PY" -u lens/scripts/eval_dist2_haystack100k.py \
  > lens/runs/dist2_recall2900k.log 2>&1
RC=$?
echo "dist2_recall2900k rc=$RC"
[ "$RC" -eq 0 ] && echo "OUTCOME: DIST2_RECALL2900K_DONE"
exit "$RC"
