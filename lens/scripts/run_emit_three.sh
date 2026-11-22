#!/bin/bash
# DOES THE WRITTEN WORKING SCALE TO THREE? (2026-11-22 14:56)
#
# MEASURED SO FAR, on the same task family and the same 95% bar:
#   one item, 2 tokens                    100.0% clean, all perturbation checks 100.0%
#   two items, 2 tokens                   100.0% clean, but flip case 88.0% / 94.0%   FAILED
#   two items, 6 tokens (written working) 100.0% clean, flip case 100.0% / 100.0%     PASSED
# So writing the comparison out rescued a choice between two at IDENTICAL parameters. The open question is where that stops.
#
# THE TASK: three digits at random positions. The model writes all three digit/position pairs, then the position and value of the
# LARGEST. Eight tokens, six of them working. Same parameters, same steps, same seeds, same bar.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN:
#   P1 clean samples: position, value and both >= 95% on both seeds.
#   P2 the flip case (a swap that changes which digit is largest, forcing the pointer to move) >= 95% on BOTH seeds.
# FALSIFIER: flip case below 95% at three items while two items pass -> the written working scales to two and stops there, and the
#   boundary is stated exactly at TWO with the training curves and the perturbation numbers as evidence.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
RUN_TAG=${RUN_TAG:-$(date +%Y%m%d-%H%M)}
OUT=lens/runs/EMIT-THREE-${RUN_TAG}.txt
: >> "$OUT"
echo "=== three-item choice with the comparison written out, bar 95%, $(date '+%F %T') ===" | tee -a "$OUT"
for S in 0 1; do
  LOG="lens/runs/chain_emit3_s${S}_${RUN_TAG}.out"
  echo "--- seed $S ---" | tee -a "$OUT"
  env -u PYTHONPATH -u PYTHONHOME PYTHONPATH=. nice -n 19 ionice -c3 taskset -c 6,7 \
    .venv-gpu/bin/python3 -u lens/explain_emit.py --task max3write --steps 6000 --batch 32 --d 64 --layers 2 --heads 4 \
    --lr 0.02 --seed "$S" --n-eval 200 > "$LOG" 2>&1
  RC=$?
  if ! grep -q 'RESULT' "$LOG"; then echo "  seed $S CRASHED rc=$RC" | tee -a "$OUT"; tail -4 "$LOG" | tee -a "$OUT"; continue; fi
  grep -E 'step 6000/' "$LOG" | tail -1 | tee -a "$OUT"
  grep -E 'RESULT|MOVED|SWAPPED|VERDICT|^P1 |^P2 |^P3 |FALSIFIER|OUTCOME' "$LOG" | tee -a "$OUT"
done
echo "EMIT-THREE COMPLETE" | tee -a "$OUT"
