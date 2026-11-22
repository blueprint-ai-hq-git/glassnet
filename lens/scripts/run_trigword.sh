#!/bin/bash
# IS THE REASON A WORD, OR A TOKEN I HANDED IT? (2026-11-22 19:39)
#
# In cuechoose the cue was a DEDICATED token id - a hint in itself, because nothing else in the input looked like it. Here the trigger
# word is drawn from the SAME id pool as the decoys: among the non-digit tokens one means something and the rest are identical-looking
# noise. The model must find it, use it, and NAME it as its reason.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN:
#   P1 reason (which word it used) correct on >= 95% of held-out examples.
#   P2 all three written tokens correct on >= 90%.
#   P3 the stated reason matches the digit actually written on >= 95%.
# FALSIFIER: reason below 80% -> the earlier 100.0% results depended on the cue being a special token, and finding a meaningful word
#   among look-alike words is a different problem that this mechanism does not solve.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
RUN_TAG=${RUN_TAG:-$(date +%Y%m%d-%H%M)}
OUT=lens/runs/TRIGWORD-${RUN_TAG}.txt
: >> "$OUT"
echo "=== reason word found among look-alike words, 3 seeds, $(date '+%F %T') ===" | tee -a "$OUT"
for S in 0 1 2; do
  LOG="lens/runs/chain_trig_s${S}_${RUN_TAG}.out"
  echo "--- seed $S ---" | tee -a "$OUT"
  env -u PYTHONPATH -u PYTHONHOME PYTHONPATH=. nice -n 19 ionice -c3 taskset -c 6,7 \
    .venv-gpu/bin/python3 -u lens/explain_emit.py --task trigword --steps 6000 --batch 32 --d 64 --layers 2 --heads 4 \
    --lr 0.02 --seed "$S" --n-eval 200 > "$LOG" 2>&1
  RC=$?
  if ! grep -q 'RESULT' "$LOG"; then echo "  seed $S CRASHED rc=$RC" | tee -a "$OUT"; tail -4 "$LOG" | tee -a "$OUT"; continue; fi
  grep -E 'RESULT|CONSISTENCY|^P1 |^P3 |OUTCOME' "$LOG" | tee -a "$OUT"
done
echo "TRIGWORD COMPLETE" | tee -a "$OUT"
cp "$OUT" lens/runs/TRIGWORD-DONE
