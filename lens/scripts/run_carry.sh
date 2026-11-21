#!/bin/bash
# L8 NEXT LEVEL: TWO-DIGIT ADDITION WITH A CARRY, SERIALISED (2026-11-21 14:40)
#
# WHY THIS AND NOT SOMETHING ELSE: the scratchpad result established that serialising the computation into tokens took addition from
# 2-7% to 100%, generalised to held-out digit pairs (98.0%/100.0%), and did NOT generalise to unseen sums (0.0%/14.0%) - so what it
# learned was a bounded counting procedure. This run asks whether the serialisation idea survives a task with a REAL intermediate value
# that cannot be read off the input.
#
#     input  [a1][a0] [two decoys] [b1][b0] [two decoys] [DELIM]
#     write  [units] [carry] [tens] [STOP]
#       units = (a0+b0) % 10 ;  carry = 1 if a0+b0 >= 10 ;  tens = (a1+b1+carry) % 10
#   Token three depends on token two, which depends on token one. That chain is the whole difficulty.
#
# MEMORISATION IS NOT AVAILABLE HERE: 10,000 possible pairs, 80% trained, and every evaluated pair on the held-out side is unseen.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN:
#   P1 learns it: >= 80% exact (all three tokens) on TRAIN pairs.
#   P2 procedure generalises: >= 60% exact on HELD-OUT pairs.
#   P3 the carry is not a special failure: with-carry accuracy within 15 points of no-carry.
# FALSIFIER: held-out <= 20% -> serialisation does not cover a real intermediate at this size, and the claim narrows honestly to
#   "counting only, no carry propagation".
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
RUN_TAG=${RUN_TAG:-$(date +%Y%m%d-%H%M)}
OUT=lens/runs/CARRY-${RUN_TAG}.txt
: >> "$OUT"
echo "=== two-digit addition with carry, serialised, $(date '+%F %T') ===" | tee -a "$OUT"
for S in 0 1; do
  LOG="lens/runs/chain_carry_s${S}_${RUN_TAG}.out"
  echo "--- seed $S ---" | tee -a "$OUT"
  env -u PYTHONPATH -u PYTHONHOME PYTHONPATH=. nice -n 19 ionice -c3 taskset -c 6,7 \
    .venv-gpu/bin/python3 -u lens/carry.py --steps 4000 --batch 32 --d 48 --layers 2 --heads 4 \
    --lr 0.02 --seed "$S" --holdout 0.20 --n-eval 200 > "$LOG" 2>&1
  RC=$?
  if ! grep -q 'TRAIN pairs' "$LOG"; then
    echo "  seed $S CRASHED rc=$RC" | tee -a "$OUT"; tail -5 "$LOG" | tee -a "$OUT"; continue
  fi
  grep -E 'TRAIN pairs|HELD-OUT pairs|^P1 |^P2 |^P3 |FALSIFIER|OUTCOME' "$LOG" | tee -a "$OUT"
done
echo "CARRY COMPLETE" | tee -a "$OUT"
