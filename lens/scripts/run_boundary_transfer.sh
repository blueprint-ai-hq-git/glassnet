#!/bin/bash
# TWO QUESTIONS AT ONCE: does it keep scaling, and does the mechanism TRANSFER? (2026-11-21 15:05)
#
# SOLVED AND MEASURED ON HELD-OUT PAIRS, both seeds where run, 38-68k parameters:
#   2-digit, one carry        100.0%   (10,000 possible pairs)
#   3-digit, two-carry chain  100.0%   (1,000,000)
#   4-digit, three carries    100.0%   (100,000,000)
#   5-digit, four carries     100.0%   (10,000,000,000)
# No boundary found yet at 5 digits. Two things decide what that means:
#
#   (a) 8 DIGITS - does the serialisation keep working at a 7-carry chain, or is there a width where it breaks?
#   (b) SUBTRACTION WITH BORROW - a DIFFERENT intermediate (borrow, not carry), so success means the mechanism is general rather than
#       tuned to addition. Tested at 3 and 5 digits.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN:
#   P1 8-digit addition generalises: held-out >= 50%.
#   P2 subtraction transfers: 3-digit held-out >= 60%.
#   P3 subtraction holds at width: 5-digit held-out >= 50%.
# FALSIFIER: any arm below 20% held-out is a real boundary or a real generalisation limit, and goes in the record as one. NOT rescued by
#   widening the model or lengthening training inside this run.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
RUN_TAG=${RUN_TAG:-$(date +%Y%m%d-%H%M)}
OUT=lens/runs/BOUNDARY-TRANSFER-${RUN_TAG}.txt
: >> "$OUT"
echo "=== boundary (8 digits) and transfer (subtraction with borrow), $(date '+%F %T') ===" | tee -a "$OUT"
run_arm() {  # op digits steps d
  local OP_=$1 D=$2 ST=$3 DD=$4
  local LOG="lens/runs/chain_bt_${OP_}_d${D}_${RUN_TAG}.out"
  echo "--- $OP_ $D digits (steps $ST, d $DD) ---" | tee -a "$OUT"
  env -u PYTHONPATH -u PYTHONHOME PYTHONPATH=. nice -n 19 ionice -c3 taskset -c 6,7 \
    .venv-gpu/bin/python3 -u lens/carryN.py --op "$OP_" --digits "$D" --steps "$ST" --batch 32 \
    --d "$DD" --layers 2 --heads 4 --lr 0.02 --seed 0 --holdout 0.20 --n-eval 200 > "$LOG" 2>&1
  local RC=$?
  if ! grep -q 'TRAIN pairs' "$LOG"; then
    echo "  CRASHED rc=$RC" | tee -a "$OUT"; tail -5 "$LOG" | tee -a "$OUT"; return
  fi
  grep -E 'TRAIN pairs|HELD-OUT pairs|^P1 |^P2 |FALSIFIER|OUTCOME' "$LOG" | tee -a "$OUT"
}
run_arm sub 3 6000 64
run_arm sub 5 6000 64
run_arm add 8 4000 64
echo "BOUNDARY-TRANSFER COMPLETE" | tee -a "$OUT"
