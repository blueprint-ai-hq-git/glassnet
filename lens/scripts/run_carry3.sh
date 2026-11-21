#!/bin/bash
# DOES SERIALISATION SCALE TO A CARRY CHAIN? THREE-DIGIT ADDITION, TWO CARRIES (2026-11-21 14:45)
#
# TWO-DIGIT WITH ONE CARRY IS SOLVED: 100.0% exact on 2,000 held-out pairs, both seeds, with-carry cases 100.0% (n=76, n=109), decoded
# greedily from the model's own outputs (lens/runs/CARRY-r1.txt). This asks whether the same trick survives a CHAIN:
#     write [sum_0][carry_0][sum_1][carry_1][sum_2][carry_2]     - six tokens, each depending on the carry before it.
# The pair space is 1,000,000, so memorising the evaluation set is not available even in principle.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN:
#   P1 learns it: >= 80% exact (all six tokens) on TRAIN-sample pairs.
#   P2 the procedure survives the chain: >= 50% exact on 200+ HELD-OUT pairs.
#   P3 the chain is not a special failure: pairs with at least one carry within 15 points of pairs with none.
# FALSIFIER: held-out <= 20% -> serialisation does not scale past ONE carry, and the claim stays exactly where it is today:
#   two-digit addition with a single carry, nothing more.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
RUN_TAG=${RUN_TAG:-$(date +%Y%m%d-%H%M)}
OUT=lens/runs/CARRY3-${RUN_TAG}.txt
: >> "$OUT"
echo "=== three-digit addition, two-carry chain, serialised, $(date '+%F %T') ===" | tee -a "$OUT"
for S in 0 1; do
  LOG="lens/runs/chain_carry3_s${S}_${RUN_TAG}.out"
  echo "--- seed $S ---" | tee -a "$OUT"
  env -u PYTHONPATH -u PYTHONHOME PYTHONPATH=. nice -n 19 ionice -c3 taskset -c 6,7 \
    .venv-gpu/bin/python3 -u lens/carryN.py --digits 3 --steps 5000 --batch 32 --d 48 --layers 2 --heads 4 \
    --lr 0.02 --seed "$S" --holdout 0.20 --n-eval 200 > "$LOG" 2>&1
  RC=$?
  if ! grep -q 'TRAIN pairs' "$LOG"; then
    echo "  seed $S CRASHED rc=$RC" | tee -a "$OUT"; tail -5 "$LOG" | tee -a "$OUT"; continue
  fi
  grep -E 'TRAIN pairs|HELD-OUT pairs|^P1 |^P2 |^P3 |FALSIFIER|OUTCOME' "$LOG" | tee -a "$OUT"
done
echo "CARRY3 COMPLETE" | tee -a "$OUT"
