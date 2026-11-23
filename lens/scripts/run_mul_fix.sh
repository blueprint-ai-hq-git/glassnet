#!/bin/bash
# MULTIPLICATION IS THE WEAK OPERATION: 70.4% vs 98.6% for + and 99.2% for -. Fix it before the app.
#
# WHY IT IS WEAK, as a hypothesis to test rather than an explanation to assert: multiplication columns reach a write carry of up to 8
# (9x9+8=89) while addition columns never exceed 1. A model whose carry is a nearly-binary signal has to learn a 0-8 range for x only.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN:
#   P1 a longer budget (12,000 steps) takes multiplication from 70.4% to >= 90% -> it was a budget problem.
#   P2 if not, the failure is concentrated in columns whose carry exceeds 4.
# FALSIFIER: multiplication still below 90% at 12,000 steps -> the single-digit multiplier is the wrong frame and x needs its own
#   written layout (partial products), which is a different build, not a longer run.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
OUT=lens/runs/MUL-FIX-$(date +%Y%m%d-%H%M).txt
: > "$OUT"
echo "=== multiplication at a longer budget, 2 seeds, $(date '+%F %T') ===" | tee -a "$OUT"
for S in 0 1; do
  LOG="lens/runs/mulfix_s${S}.out"
  env -u PYTHONPATH -u PYTHONHOME PYTHONPATH=. nice -n 19 ionice -c3 taskset -c 6,7 \
    .venv-gpu/bin/python3 -u lens/carryN.py --op mul --digits 3 --steps 12000 --batch 32 \
    --d 64 --layers 2 --heads 4 --lr 0.02 --seed "$S" --holdout 0.20 --n-eval 500 > "$LOG" 2>&1
  echo "--- seed $S ---" | tee -a "$OUT"
  grep -E 'model: .*parameters|HELD-OUT pairs|OUTCOME' "$LOG" | tee -a "$OUT"
done
echo "MUL-FIX COMPLETE" | tee -a "$OUT"
cp "$OUT" lens/runs/MUL-FIX-DONE
