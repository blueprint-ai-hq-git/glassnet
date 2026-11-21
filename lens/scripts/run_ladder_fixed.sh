#!/bin/bash
# REPLICATION ON THE FIXED INSTRUMENT (2026-11-21 14:28)
#
# The batch-leak fix invalidated every probe number measured today, so the ladder is re-run on the corrected model. Same six rungs, one
# seed each, nothing else changed.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN (if the diagnosis "the operation is the wall" is real):
#   copy1 >= 90%, copylast >= 90%, copyfirst >= 70%, max2 >= 80%, and BOTH arithmetic rungs <= 25%.
# FALSIFIER: if either arithmetic rung reaches >= 80% on the fixed instrument, the earlier failure was an artefact of the leak, the claim
#   "computation is the wall" is WRONG, and it is withdrawn in public.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
RUN_TAG=${RUN_TAG:-$(date +%Y%m%d-%H%M)}
OUT=lens/runs/LADDER-FIXED-${RUN_TAG}.txt
: >> "$OUT"
echo "=== ladder on the FIXED instrument (no batch leak), $(date '+%F %T') ===" | tee -a "$OUT"
for TASK in copy1 copylast copyfirst max2 sum2fixed sum2; do
  LOG="lens/runs/chain_fixed_${TASK}_${RUN_TAG}.out"
  echo "--- $TASK ---" | tee -a "$OUT"
  env -u PYTHONPATH -u PYTHONHOME PYTHONPATH=. nice -n 19 ionice -c3 taskset -c 6,7 \
    .venv-gpu/bin/python3 -u lens/salience.py --task "$TASK" --steps 2500 --head-steps 1 --n-truth 4 --n-eval 2 \
    --n-pos 8 --d 48 --layers 2 --heads 4 --lr 0.02 --seed 0 > "$LOG" 2>&1
  RC=$?
  ACC=$(grep -oE 'ANSWER ACCURACY on the probe task: [0-9.]+' "$LOG" | grep -oE '[0-9.]+$')
  if [ -z "$ACC" ]; then echo "  CRASHED rc=$RC" | tee -a "$OUT"; tail -4 "$LOG" | tee -a "$OUT"; continue; fi
  echo "  answer accuracy ${ACC}%" | tee -a "$OUT"
done
echo "LADDER-FIXED COMPLETE" | tee -a "$OUT"
