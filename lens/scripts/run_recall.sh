#!/bin/bash
# L1 MEMORY'S PRECONDITION: how far back can this model read? (2026-11-21 12:30)
#
# WHY THIS COMES BEFORE BUILDING MEMORY: the readable window bank measured +0.49 against a +1.0 bar on ordinary next-token text and has
# been HANGING since. But ordinary text almost never asks the model to reach far back, so that test could not have shown what memory is
# FOR. This measures retrieval at a distance with a single set of weights scored at every distance 0..19, so no distance is confounded by
# a different model or a different run.
#
# THE DECISION THIS MAKES POSSIBLE: if plain attention already reads 20 positions back at this size, an explicit memory bank is redundant
# and L1 closes honestly as "not needed at this scale". If accuracy collapses at 4-6, memory has a measured job and the target is exact.
#
# PREDICTIONS: P1 near (q=0..2) >= 80%. P2 far (q=16..19) <= 25%. P3 Spearman(q, accuracy) <= -0.70.
# FALSIFIER: every distance >= 80% -> MEMORY_REDUNDANT (a real answer, not a failure).
# HONEST LIMIT: this is retrieval by POSITION (the query token states the distance), not by CONTENT. A negative here does not license a
#   claim about content-based recall.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
RUN_TAG=${RUN_TAG:-$(date +%Y%m%d-%H%M)}
OUT=lens/runs/RECALL-${RUN_TAG}.txt
: >> "$OUT"
echo "=== how far back can it read? 3 seeds, $(date '+%F %T') ===" | tee -a "$OUT"
for S in 0 1 2; do
  LOG="lens/runs/chain_recall_s${S}_${RUN_TAG}.out"
  echo "--- seed $S ---" | tee -a "$OUT"
  env -u PYTHONPATH -u PYTHONHOME PYTHONPATH=. nice -n 19 ionice -c3 taskset -c 6,7 \
    .venv-gpu/bin/python3 -u lens/recall.py --steps 2500 --batch 32 --d 48 --layers 2 --heads 4 --lr 0.02 \
    --seed "$S" --per-q 40 > "$LOG" 2>&1
  RC=$?
  if ! grep -q 'OUTCOME' "$LOG"; then
    echo "  seed $S CRASHED rc=$RC - tail:" | tee -a "$OUT"; tail -6 "$LOG" | tee -a "$OUT"; continue
  fi
  grep -E '^near |^P1 |^P2 |^P3 |FALSIFIER|OUTCOME' "$LOG" | tee -a "$OUT"
  grep -E '^  [0-9]+ ' "$LOG" | tee -a "$OUT"
done
echo "RECALL COMPLETE" | tee -a "$OUT"
