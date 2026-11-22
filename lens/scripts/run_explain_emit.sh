#!/bin/bash
# CAN IT SAY WHICH INPUT IT USED, AS PART OF ITS OWN ANSWER? (2026-11-22 14:00)
#
# TWO MEASUREMENTS BOUND THE QUESTION:
#   1. distraction does NOT hurt it - 100.0% at 8, 16, 32 AND 64 decoy positions (lens/runs/DISTRACTOR-r2.txt). So it BEHAVES
#      as if it knows what matters.
#   2. the probe that tried to REPORT which position mattered failed - 77 out of 100 against a bar of 90.
# It acts correctly but cannot say what it acted on. That gap is the target.
#
# THE FIX FOLLOWS FROM THIS PROJECT'S OWN DISCOVERY: the machine could not add until it was allowed to WRITE the working out.
# So do not probe it with a read-out head - ask it to WRITE the answer down as two tokens: [which position][the digit].
# If it can, the explanation is the model's own output, visible and checkable - not a probe bolted on afterwards.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN:
#   P1 position stated correctly >= 90%
#   P2 digit still correct >= 95%
#   P3 both together >= 85% (the answer is usable as an explanation)
# FALSIFIER: position < 80% -> it cannot state which input it used even when asked to write it down.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
RUN_TAG=${RUN_TAG:-$(date +%Y%m%d-%H%M)}
OUT=lens/runs/EXPLAIN-EMIT-${RUN_TAG}.txt
: >> "$OUT"
echo "=== can it state which input it used? 3 seeds, $(date '+%F %T') ===" | tee -a "$OUT"
for S in 0 1 2; do
  LOG="lens/runs/chain_emit_s${S}_${RUN_TAG}.out"
  echo "--- seed $S ---" | tee -a "$OUT"
  env -u PYTHONPATH -u PYTHONHOME PYTHONPATH=. nice -n 19 ionice -c3 taskset -c 8,9 \
    .venv-gpu/bin/python3 -u lens/explain_emit.py --steps 6000 --batch 32 --d 64 --layers 2 --heads 4 \
    --lr 0.02 --seed "$S" --n-eval 200 > "$LOG" 2>&1
  RC=$?
  if ! grep -q 'RESULT' "$LOG"; then
    echo "  seed $S CRASHED rc=$RC" | tee -a "$OUT"; tail -4 "$LOG" | tee -a "$OUT"; continue
  fi
  grep -E 'step 6000/' "$LOG" | tail -1 | tee -a "$OUT"
  grep -E 'RESULT|^P1 |^P2 |^P3 |FALSIFIER|OUTCOME' "$LOG" | tee -a "$OUT"
done
echo "EXPLAIN-EMIT COMPLETE" | tee -a "$OUT"
