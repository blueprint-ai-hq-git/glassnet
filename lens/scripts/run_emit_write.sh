#!/bin/bash
# THE REPRESENTATION ATTACK: WRITE THE COMPARISON OUT (2026-11-22 14:36)
#
# WHERE WE ARE, MEASURED: two-digit explanation is perfect on clean samples (position/value/both 100.0%) but on the FLIP case -
# swap the larger digit so the other becomes larger, forcing the pointer to move - the stated position is only 88.0% / 94.0%
# against a 95% bar. Giving it 3.3x more room changed nothing (92.5 / 89.5), so it is NOT capacity. That leaves HOW THE CHOICE IS
# WRITTEN DOWN.
#
# THE ONE CHANGE: instead of answering in one step, the model must WRITE THE COMPARISON OUT first, then the answer:
#
#     [pos of digit 1][digit 1] [pos of digit 2][digit 2] [pos of the LARGER][the larger]
#
# Six tokens, where the first four are the working and the last two are the answer. This is exactly the trick that made arithmetic
# work (carrying at 100.0% only once the carry had somewhere to be written) applied to a CHOICE instead of a carry. Parameters,
# steps, seeds and the bar are all unchanged from the run that failed.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN:
#   P1 the flip-case position reaches >= 95% on both seeds - the bar it failed. This is the only claim that matters.
#   P2 the clean-sample position stays >= 95%.
# FALSIFIER: flip-case position still < 95% with the working written out -> writing the working does NOT rescue a choice between
#   two items, and the boundary "reliable reason for one item, 88-94% for a choice between two" is final for this architecture.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
RUN_TAG=${RUN_TAG:-$(date +%Y%m%d-%H%M)}
OUT=lens/runs/EMIT-WRITE-${RUN_TAG}.txt
: >> "$OUT"
echo "=== two-item choice, with the comparison WRITTEN OUT, bar unchanged at 95%, $(date '+%F %T') ===" | tee -a "$OUT"
for S in 0 1; do
  LOG="lens/runs/chain_emitw_s${S}_${RUN_TAG}.out"
  echo "--- seed $S ---" | tee -a "$OUT"
  env -u PYTHONPATH -u PYTHONHOME PYTHONPATH=. nice -n 19 ionice -c3 taskset -c 6,7 \
    .venv-gpu/bin/python3 -u lens/explain_emit.py --task max2write --steps 6000 --batch 32 --d 64 --layers 2 --heads 4 \
    --lr 0.02 --seed "$S" --n-eval 200 > "$LOG" 2>&1
  RC=$?
  if ! grep -q 'RESULT' "$LOG"; then echo "  seed $S CRASHED rc=$RC" | tee -a "$OUT"; tail -4 "$LOG" | tee -a "$OUT"; continue; fi
  grep -E 'step 6000/' "$LOG" | tail -1 | tee -a "$OUT"
  grep -E 'RESULT|MOVED|SWAPPED|VERDICT|^P1 |^P2 |^P3 |FALSIFIER|OUTCOME' "$LOG" | tee -a "$OUT"
done
echo "EMIT-WRITE COMPLETE" | tee -a "$OUT"
