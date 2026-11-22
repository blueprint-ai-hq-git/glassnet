#!/bin/bash
# THE NEXT RUNG: TWO RELEVANT INPUTS, NOT ONE (2026-11-22 14:08)
#
# One position is now perfect: the model writes [where the digit is][the digit] and it follows the input under perturbation,
# 100.0% on three seeds. That is the easiest possible explanation, because there is one thing to point at.
#
# THE HARDER CASE: two digits at random positions, and the answer is the LARGER one. Now the model must SELECT two things,
# COMPARE them, and report the position of the winner plus its value:
#
#     [position of the larger digit] [the larger digit]
#
# This is read + select + compare + report, in one output, with the reason visible. max2 WITHOUT the explanation already
# scored 100.0%, so the question here is precise: does adding the explanation cost anything, and is the stated position right?
#
# PREDICTIONS, WRITTEN BEFORE THE RUN:
#   P1 position of the larger digit stated correctly >= 90%
#   P2 the larger value stated correctly >= 95%
#   P3 both >= 85%
# FALSIFIER: position < 80% -> it can point at one thing but cannot justify a choice between two, which bounds "readable
#   reasons" to single-item decisions.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
RUN_TAG=${RUN_TAG:-$(date +%Y%m%d-%H%M)}
OUT=lens/runs/EXPLAIN-EMIT-TWO-${RUN_TAG}.txt
: >> "$OUT"
echo "=== can it justify a choice between TWO digits? 2 seeds, $(date '+%F %T') ===" | tee -a "$OUT"
for S in 0 1; do
  LOG="lens/runs/chain_emit2_s${S}_${RUN_TAG}.out"
  echo "--- seed $S ---" | tee -a "$OUT"
  env -u PYTHONPATH -u PYTHONHOME PYTHONPATH=. nice -n 19 ionice -c3 taskset -c 6,7 \
    .venv-gpu/bin/python3 -u lens/explain_emit.py --task max2 --steps 6000 --batch 32 --d 64 --layers 2 --heads 4 \
    --lr 0.02 --seed "$S" --n-eval 200 > "$LOG" 2>&1
  RC=$?
  if ! grep -q 'RESULT' "$LOG"; then
    echo "  seed $S CRASHED rc=$RC" | tee -a "$OUT"; tail -4 "$LOG" | tee -a "$OUT"; continue
  fi
  grep -E 'step 6000/' "$LOG" | tail -1 | tee -a "$OUT"
  grep -E 'RESULT|MOVED|SWAPPED|left unchanged|VERDICT|^P1 |^P2 |^P3 |FALSIFIER|OUTCOME' "$LOG" | tee -a "$OUT"
done
echo "EMIT-TWO COMPLETE" | tee -a "$OUT"
