#!/bin/bash
# IS THE 88-94% A CAPACITY LIMIT? ONE CHANGE: MORE ROOM (2026-11-22 14:20)
#
# MEASURED BASIS: two-digit explanation reaches position 100.0% / value 100.0% / both 100.0% on the clean samples, but on the FLIP case
# (swap the larger digit so the other becomes larger, forcing the pointer to move) the position is only 88.0% and 94.0% - below the 95%
# bar set before that run. The bar does not move.
#
# THE ONE CHANGE: d 64 -> 96 and layers 2 -> 3. Nothing else. Same task, same steps, same seeds, same bar.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN:
#   P1 the flip-case position reaches >= 95% on BOTH seeds -> the gap was capacity, and the two-item explanation becomes reliable.
#   P2 the clean-sample headline stays >= 95% (no cost paid for the extra room).
# FALSIFIER: flip-case position still < 95% with more room -> this is not capacity, the honest boundary stays "the reason is reliable
#   for ONE item and 88-94% for a choice between two".
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
RUN_TAG=${RUN_TAG:-$(date +%Y%m%d-%H%M)}
OUT=lens/runs/EXPLAIN-TWO-BIG-${RUN_TAG}.txt
: >> "$OUT"
echo "=== two-item explanation with more room (d96 L3), bar unchanged at 95%, $(date '+%F %T') ===" | tee -a "$OUT"
for S in 0 1; do
  LOG="lens/runs/chain_emit2big_s${S}_${RUN_TAG}.out"
  echo "--- seed $S ---" | tee -a "$OUT"
  env -u PYTHONPATH -u PYTHONHOME PYTHONPATH=. nice -n 19 ionice -c3 taskset -c 6,7 \
    .venv-gpu/bin/python3 -u lens/explain_emit.py --task max2 --steps 6000 --batch 32 --d 96 --layers 3 --heads 4 \
    --lr 0.02 --seed "$S" --n-eval 200 > "$LOG" 2>&1
  RC=$?
  if ! grep -q 'RESULT' "$LOG"; then echo "  seed $S CRASHED rc=$RC" | tee -a "$OUT"; tail -4 "$LOG" | tee -a "$OUT"; continue; fi
  grep -E 'model: .* parameters' "$LOG" | head -1 | tee -a "$OUT"
  grep -E 'RESULT|MOVED|SWAPPED|VERDICT|^P1 |^P2 |^P3 |OUTCOME' "$LOG" | tee -a "$OUT"
done
echo "EMIT-TWO-BIG COMPLETE" | tee -a "$OUT"
