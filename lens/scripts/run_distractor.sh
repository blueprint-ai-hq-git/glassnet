#!/bin/bash
# IS THERE ANY HEADROOM FOR "KNOWING WHAT MATTERS"? (2026-11-22 09:00)
#
# THE OWNER'S ASK, twice: "it knows what is important and what is not", built inside the network. Before building an importance mechanism I have
# to know whether distraction actually hurts this model - if it already ignores junk perfectly, an importance gate would be decoration and I
# would just be adding a part that cannot possibly help.
#
# THE MEASUREMENT: the copy1 task (find the ONE real digit among fakes and copy it), same everything, with the number of positions growing
# 8 -> 16 -> 32 -> 64. More positions means more fakes to ignore, and only one real digit.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN:
#   P1 if accuracy stays >= 95% at 64 positions, the model ALREADY ignores distractors perfectly, an importance gate has NO measurable job at
#      this size, and the honest report is "importance is not the bottleneck" - no layer gets built to solve a problem that does not exist.
#   P2 if accuracy falls below 90% at 64 positions, distraction genuinely hurts and an importance mechanism has measured headroom, which is
#      then worth building and has a target to beat.
# FALSIFIER for the whole line: if accuracy FALLS, the "knows what matters" claim is live and must be earned; if it does not fall, the claim
#   is not needed and gets closed the same way memory and self-assessment were closed.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
RUN_TAG=${RUN_TAG:-$(date +%Y%m%d-%H%M)}
OUT=lens/runs/DISTRACTOR-${RUN_TAG}.txt
: >> "$OUT"
echo "=== does distraction hurt it at all? copy1 at 8/16/32/64 positions, $(date '+%F %T') ===" | tee -a "$OUT"
for POS in 8 16 32 64; do
  LOG="lens/runs/chain_dist_p${POS}_${RUN_TAG}.out"
  echo "--- $POS positions ---" | tee -a "$OUT"
  env -u PYTHONPATH -u PYTHONHOME PYTHONPATH=. nice -n 19 ionice -c3 taskset -c 6,7 \
    .venv-gpu/bin/python3 -u lens/salience.py --task copy1 --steps 3000 --head-steps 1 --n-truth 4 --n-eval 2 \
    --n-pos "$POS" --d 48 --layers 2 --heads 4 --lr 0.02 --seed 0 > "$LOG" 2>&1
  RC=$?
  ACC=$(grep -oE 'ANSWER ACCURACY on the probe task: [0-9.]+' "$LOG" | grep -oE '[0-9.]+$')
  if [ -z "$ACC" ]; then echo "  CRASHED rc=$RC" | tee -a "$OUT"; tail -4 "$LOG" | tee -a "$OUT"; continue; fi
  echo "  accuracy ${ACC}%  (chance is 10%)" | tee -a "$OUT"
done
echo "DISTRACTOR COMPLETE" | tee -a "$OUT"
