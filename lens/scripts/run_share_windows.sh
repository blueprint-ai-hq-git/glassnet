#!/bin/bash
# IS EVERYTHING I JUST CLAIMED STABLE WITH MORE WINDOWS? (2026-11-22 15:20)
#
# Every number in the last two documents rests on n=60 windows. The three concentration figures agreed within 2.3 points, and that
# agreement is what I called "a ceiling of this shape" - but three estimates from 60 samples each can agree and still be biased. Before
# the ceiling is used to justify a structural repair, the same measurement is repeated at 200 windows on the same checkpoint.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN:
#   P1 at 200 windows the positive-supply count stays within +-2 of 23, and the concept share stays within +-50 points of 993.4%.
#   P2 the top-8 concentration stays within +-3 points of 68.2% and STILL misses the 80% bar.
# FALSIFIER: if the concentration moves more than 5 points at 200 windows, then the 66-68% "ceiling" was sample noise and no
#   structural claim about it may be made.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
RUN_TAG=${RUN_TAG:-$(date +%Y%m%d-%H%M)}
OUT=lens/runs/SHARE-WINDOWS-${RUN_TAG}.txt
: >> "$OUT"
echo "=== is the concentration ceiling stable at 200 windows? $(date '+%F %T') ===" | tee -a "$OUT"
for W in 60 200; do
  LOG="lens/runs/chain_sharew_${W}_${RUN_TAG}.out"
  echo "--- $W windows ---" | tee -a "$OUT"
  env -u PYTHONPATH -u PYTHONHOME PYTHONPATH=. nice -n 19 ionice -c3 taskset -c 6,7 \
    .venv-gpu/bin/python3 -u tools/concept_rank.py --ckpt lens/runs/chat/d1024_s1_best.npz --windows "$W" --top 8 --fixed-runner > "$LOG" 2>&1
  RC=$?
  if ! grep -q 'accounts for' "$LOG"; then echo "  CRASHED rc=$RC" | tee -a "$OUT"; tail -3 "$LOG" | tee -a "$OUT"; continue; fi
  grep -E 'windows:.*max \|sum|POSITIVE|accounts for|top-8 concepts among|entropy' "$LOG" | tee -a "$OUT"
done
echo "SHARE-WINDOWS COMPLETE" | tee -a "$OUT"
