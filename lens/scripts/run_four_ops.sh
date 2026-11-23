#!/bin/bash
# ALL FOUR OPERATIONS, ONE MECHANISM, WITH THE WORKING WRITTEN OUT (2026-11-23 06:55)
#
# The goal now includes addition, subtraction, multiplication and division. Addition and subtraction already stand at 100.0% on unseen
# operands (2-8 digits). Multiplication and division are new: both are now generated with the SAME written-out trace convention, least
# significant column first, so a person can check every step by hand:
#
#   a x b   ->  [column digit][carry] ... with the final carry written as the leading digit
#   a / b   ->  the quotient digits, EXACT division only (problems are built as q*b, so there is never a remainder to fudge)
#
# PREDICTIONS, WRITTEN BEFORE THE RUN:
#   P1 every operation reaches >= 90% exact on 500 HELD-OUT problems never trained on.
#   P2 multiplication and division do not need materially more steps than addition to reach 90% token accuracy.
# FALSIFIER: any operation below 60% held-out -> that operation does not fit the written-out mechanism, and the honest claim narrows to
#   the operations that do.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
RUN_TAG=${RUN_TAG:-$(date +%Y%m%d-%H%M)}
OUT=lens/runs/FOUR-OPS-${RUN_TAG}.txt
: >> "$OUT"
echo "=== four operations, written working, 3-digit operands, 2 seeds each, $(date '+%F %T') ===" | tee -a "$OUT"
for OP in add sub mul div; do
  for S in 0 1; do
    LOG="lens/runs/chain_op_${OP}_s${S}_${RUN_TAG}.out"
    echo "--- $OP seed $S ---" | tee -a "$OUT"
    env -u PYTHONPATH -u PYTHONHOME PYTHONPATH=. nice -n 19 ionice -c3 taskset -c 6,7 \
      .venv-gpu/bin/python3 -u lens/carryN.py --op "$OP" --digits 3 --steps 6000 --batch 32 \
      --d 64 --layers 2 --heads 4 --lr 0.02 --seed "$S" --holdout 0.20 --n-eval 500 > "$LOG" 2>&1
    RC=$?
    if ! grep -q 'HELD-OUT pairs' "$LOG"; then echo "  CRASHED rc=$RC" | tee -a "$OUT"; tail -3 "$LOG" | tee -a "$OUT"; continue; fi
    grep -E 'model: .* parameters' "$LOG" | head -1 | tee -a "$OUT"
    grep -E 'HELD-OUT pairs|TRAIN pairs|OUTCOME' "$LOG" | tee -a "$OUT"
  done
done
echo "FOUR-OPS COMPLETE" | tee -a "$OUT"
cp "$OUT" lens/runs/FOUR-OPS-DONE
