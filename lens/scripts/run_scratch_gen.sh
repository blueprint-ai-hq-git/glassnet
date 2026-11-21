#!/bin/bash
# L8b: IS THE SCRATCHPAD A PROCEDURE OR A LOOKUP TABLE? (2026-11-21 14:30)
#
# WHAT IT JUST DID: with all 100 digit pairs available for training, the scratchpad reached 100.0% exact-count accuracy on two seeds,
# against 2-7% for the single-token answer. But 100 possible pairs is small enough to MEMORISE, so that number does not by itself show
# computation. This run removes the possibility of memorising the test cases.
#
# THE SPLIT (two different generalisation tests at once):
#   --holdout-pairs 20 : 20 of the 100 pairs NEVER appear in training, and are scored separately.
#   --train-max-sum 12 : pairs whose sum exceeds 12 NEVER appear in training, so sums 13-18 are unseen by RANGE.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN:
#   P4 a PROCEDURE generalises: held-out pairs >= 80% exact.
#   P5 range generalisation: unseen sum range >= 60% exact.
# MEMORISATION FALSIFIER: held-out pairs <= 30% -> the 100% was a lookup table in the output format, NOT computation, and the scratchpad
#   claim is withdrawn in public.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
RUN_TAG=${RUN_TAG:-$(date +%Y%m%d-%H%M)}
OUT=lens/runs/SCRATCH-GEN-${RUN_TAG}.txt
: >> "$OUT"
echo "=== L8b: procedure or lookup table? held-out pairs + unseen sum range, $(date '+%F %T') ===" | tee -a "$OUT"
for S in 0 1; do
  LOG="lens/runs/chain_sgen_s${S}_${RUN_TAG}.out"
  echo "--- seed $S ---" | tee -a "$OUT"
  env -u PYTHONPATH -u PYTHONHOME PYTHONPATH=. nice -n 19 ionice -c3 taskset -c 6,7 \
    .venv-gpu/bin/python3 -u lens/scratchpad.py --steps 2500 --batch 32 --d 48 --layers 2 --heads 4 \
    --lr 0.02 --seed "$S" --n-eval 100 --holdout-pairs 20 --train-max-sum 12 > "$LOG" 2>&1
  RC=$?
  if ! grep -q 'exact-count accuracy' "$LOG"; then
    echo "  seed $S CRASHED rc=$RC" | tee -a "$OUT"; tail -5 "$LOG" | tee -a "$OUT"; continue
  fi
  grep -E 'train pairs|TRAIN pairs|HELD-OUT pairs|unseen SUM RANGE|MEMORISATION|^  P4|^  P5|OUTCOME' "$LOG" | tee -a "$OUT"
done
echo "SCRATCH-GEN COMPLETE" | tee -a "$OUT"
