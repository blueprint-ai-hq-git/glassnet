#!/bin/bash
# IS IT DISTANCE OR IS IT ARITHMETIC? Two rungs that isolate positional reading (2026-11-21 13:35)
#
# WHAT THE EVIDENCE NOW SAYS: the ladder showed selection+comparison work (copy1 98.0%, max2 92.0%) while both arithmetic rungs fail
# BELOW chance (sum2fixed 2.0%, sum2 8.0%). The distance-recall run then failed at EVERY distance including distance 0 (near 8.3%, far
# 8.1%, flat at chance) - so the failure is not a long-range memory problem and L1's precondition cannot even be measured until this is
# understood.
#
# Two possibilities remain, and these two rungs separate them:
#   copylast   one digit at the LAST position, answer = it. No distance, no arithmetic - just read the most recent digit.
#   copyfirst  the same job with the digit at position 0, seven decoys after it. Same content, only the DISTANCE differs.
# The only difference between them is distance, so the comparison is causal.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN:
#   P1 copylast is learned: >= 90% answer accuracy. (If this fails, reading even the most recent position is broken.)
#   P2 copyfirst fails: <= 25%. If so, distance is the blocker and an explicit memory bank has a measured job.
#   P3 if BOTH are >= 90%, distance is not the blocker at all and the arithmetic failures are purely arithmetic.
# FALSIFIER: copylast < 50% -> the model cannot read its own most recent token, which is a more basic defect than anything discussed so
#   far, and nothing above it can be interpreted.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
RUN_TAG=${RUN_TAG:-$(date +%Y%m%d-%H%M)}
OUT=lens/runs/POSITION-LADDER-${RUN_TAG}.txt
: >> "$OUT"
echo "=== distance or arithmetic? copylast vs copyfirst, 2 seeds each, $(date '+%F %T') ===" | tee -a "$OUT"
for TASK in copylast copyfirst; do
  for S in 0 1; do
    LOG="lens/runs/chain_pos_${TASK}_s${S}_${RUN_TAG}.out"
    echo "--- $TASK seed $S ---" | tee -a "$OUT"
    env -u PYTHONPATH -u PYTHONHOME PYTHONPATH=. nice -n 19 ionice -c3 taskset -c 10,11 \
      .venv-gpu/bin/python3 -u lens/salience.py --task "$TASK" --steps 2500 --head-steps 1 --n-truth 4 --n-eval 2 \
      --n-pos 8 --d 48 --layers 2 --heads 4 --lr 0.02 --seed "$S" > "$LOG" 2>&1
    RC=$?
    ACC=$(grep -oE 'ANSWER ACCURACY on the probe task: [0-9.]+' "$LOG" | grep -oE '[0-9.]+$')
    if [ -z "$ACC" ]; then echo "  CRASHED rc=$RC" | tee -a "$OUT"; tail -4 "$LOG" | tee -a "$OUT"; continue; fi
    echo "  answer accuracy ${ACC}%" | tee -a "$OUT"
  done
done
echo "POSITION-LADDER COMPLETE" | tee -a "$OUT"
