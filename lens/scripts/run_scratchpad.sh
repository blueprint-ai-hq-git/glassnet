#!/bin/bash
# L8 SCRATCHPAD: addition as counting, written out one token at a time (2026-11-21 14:50)
#
# DECIDED BY THE PRE-REGISTERED FALSIFIER, not by preference: L7's loop left arithmetic at 7.0% for R=1, 4 and 8, so repeated passes do
# not supply computation. The next lever that is not "make it bigger" is changing WHAT THE MODEL WRITES.
#
# THE FORMAT: input 2 digits + 6 decoys, then DELIM, then the model must WRITE (d1+d2) ONE tokens and then STOP. Writing d1 ones and
# continuing for d2 more is serial: each token is a step, and the count lives in the sequence where a human can check it.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN:
#   P1 exact-count accuracy >= 50% (against 2-7% for the single-token answer).
#   P2 within +-1 >= 80%, so it is close even when imperfect.
#   P3 copy1 still >= 90%, so the format change did not break what worked (checked in the loop run: 100.0%).
# FALSIFIER: <= 20% exact -> writing the computation out does not help either, and the wall is more basic than loop count OR output format.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
RUN_TAG=${RUN_TAG:-$(date +%Y%m%d-%H%M)}
OUT=lens/runs/SCRATCHPAD-${RUN_TAG}.txt
: >> "$OUT"
echo "=== L8 scratchpad: addition as counting, $(date '+%F %T') ===" | tee -a "$OUT"
for S in 0 1; do
  LOG="lens/runs/chain_scratch_s${S}_${RUN_TAG}.out"
  echo "--- seed $S ---" | tee -a "$OUT"
  env -u PYTHONPATH -u PYTHONHOME PYTHONPATH=. nice -n 19 ionice -c3 taskset -c 6,7 \
    .venv-gpu/bin/python3 -u lens/scratchpad.py --steps 2500 --batch 32 --d 48 --layers 2 --heads 4 \
    --lr 0.02 --seed "$S" --n-eval 100 > "$LOG" 2>&1
  RC=$?
  if ! grep -q 'exact-count accuracy' "$LOG"; then
    echo "  seed $S CRASHED rc=$RC" | tee -a "$OUT"; tail -5 "$LOG" | tee -a "$OUT"; continue
  fi
  grep -E '^exact-count|^P1 |^P2 |FALSIFIER|OUTCOME' "$LOG" | tee -a "$OUT"
done
echo "SCRATCHPAD COMPLETE" | tee -a "$OUT"
