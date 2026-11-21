#!/bin/bash
# WHERE DOES SERIALISED ARITHMETIC STOP? Digit width 4 and 5 (2026-11-21 14:45)
#
# ALREADY SOLVED, on held-out pairs, both seeds: 2 digits with one carry 100.0%, 3 digits with a two-carry chain 100.0% (2000 unseen pairs
# each, out of 10,000 and 1,000,000 possible). This run finds the boundary instead of assuming there is none.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN:
#   P1 4-digit width is learned: >= 80% exact on train-sample pairs and >= 50% on HELD-OUT pairs.
#   P2 5-digit width is learned: same bars.
# FALSIFIER: if a width fails (< 20% held-out) the boundary is between the widths that work and that one, and it goes in the record as a
#   real property of the architecture at this size - not as a reason to widen the model inside the same run.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
RUN_TAG=${RUN_TAG:-$(date +%Y%m%d-%H%M)}
OUT=lens/runs/CARRY-SCALE-${RUN_TAG}.txt
: >> "$OUT"
echo "=== digit-width boundary hunt: 4 then 5 digits, $(date '+%F %T') ===" | tee -a "$OUT"
for D in 4 5; do
  LOG="lens/runs/chain_scale_d${D}_${RUN_TAG}.out"
  echo "--- digits $D ---" | tee -a "$OUT"
  env -u PYTHONPATH -u PYTHONHOME PYTHONPATH=. nice -n 19 ionice -c3 taskset -c 6,7 \
    .venv-gpu/bin/python3 -u lens/carryN.py --digits "$D" --steps 6000 --batch 32 --d 64 --layers 2 --heads 4 \
    --lr 0.02 --seed 0 --holdout 0.20 --n-eval 200 > "$LOG" 2>&1
  RC=$?
  if ! grep -q 'TRAIN pairs' "$LOG"; then
    echo "  digits $D CRASHED rc=$RC" | tee -a "$OUT"; tail -5 "$LOG" | tee -a "$OUT"; continue
  fi
  grep -E 'TRAIN pairs|HELD-OUT pairs|^P1 |^P2 |FALSIFIER|OUTCOME' "$LOG" | tee -a "$OUT"
done
echo "CARRY-SCALE COMPLETE" | tee -a "$OUT"
