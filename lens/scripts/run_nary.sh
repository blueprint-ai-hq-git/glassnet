#!/bin/bash
# DOES THE MECHANISM EXTEND TO N-ARY ADDITION? Three addends (2026-11-21 20:10)
#
# WHAT IS ALREADY SOLVED, all on 2,000 held-out pairs: addition at 2/3/4/5/8 digits (carry chains of 1-7 intermediates) and subtraction with
# borrow at 3 and 5 digits. Every one of those is BINARY. This run asks whether the same written-out mechanism survives a column that has
# THREE inputs plus the carry - which is a genuinely harder column rule, since the carry out can now be 2, not just 1.
#
#     write [sum_0][carry_0][sum_1][carry_1][sum_2][carry_2]   for  a + b + c
#
# PREDICTIONS, WRITTEN BEFORE THE RUN:
#   P1 it learns: >= 80% exact (all six tokens) on TRAIN-sample triples.
#   P2 it generalises: >= 50% exact on HELD-OUT triples.
# FALSIFIER: held-out <= 20% -> the written-out mechanism does not extend beyond binary, and the honest boundary of the claim is exactly
#   "addition and subtraction of TWO numbers", nothing wider.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
RUN_TAG=${RUN_TAG:-$(date +%Y%m%d-%H%M)}
OUT=lens/runs/NARY-${RUN_TAG}.txt
: >> "$OUT"
echo "=== three-addend addition, serialised, $(date '+%F %T') ===" | tee -a "$OUT"
for S in 0 1; do
  LOG="lens/runs/chain_nary_s${S}_${RUN_TAG}.out"
  echo "--- seed $S ---" | tee -a "$OUT"
  env -u PYTHONPATH -u PYTHONHOME PYTHONPATH=. nice -n 19 ionice -c3 taskset -c 6,7 \
    .venv-gpu/bin/python3 -u lens/carryN.py --op add --addends 3 --digits 3 --steps 6000 --batch 32 \
    --d 64 --layers 2 --heads 4 --lr 0.02 --seed "$S" --holdout 0.20 --n-eval 200 > "$LOG" 2>&1
  RC=$?
  if ! grep -q 'TRAIN pairs' "$LOG"; then
    echo "  seed $S CRASHED rc=$RC" | tee -a "$OUT"; tail -5 "$LOG" | tee -a "$OUT"; continue
  fi
  grep -E 'step [0-9]+/6000' "$LOG" | tail -2 | tee -a "$OUT"
  grep -E 'TRAIN pairs|HELD-OUT pairs|^P1 |^P2 |FALSIFIER|OUTCOME' "$LOG" | tee -a "$OUT"
done
echo "NARY COMPLETE" | tee -a "$OUT"
