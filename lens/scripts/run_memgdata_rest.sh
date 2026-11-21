#!/bin/bash
# FINISH THE PAUSED DATA RUN: seeds 1 and 2 only (2026-11-21 10:55)
#
# Seed 0 already finished before the machine was shut down last night: held-out rule accuracy 38.17% at 5000 pairs, against the
# 600-pair mean of 36.72%. That is +1.45 points for 8.3x the data, which points at the pre-registered falsifier ("stays below 45%
# even with 5000 pairs"). The replication rule says a falsifier may not rest on one checkpoint, so seeds 1 and 2 run here.
# Nothing changes: same script, same model, same steps. Seed 0 is NOT re-run - its bytes are not overwritten.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
RUN_TAG=${RUN_TAG:-$(date +%Y%m%d-%H%M)}
OUT=lens/runs/MEMG-DATA-${RUN_TAG}.txt
: >> "$OUT"
echo "=== 5000 rule pairs, seeds 1-2 (seed 0 = 38.17%), $(date '+%F %T') ===" | tee -a "$OUT"
for S in 1 2; do
  LOG="lens/runs/chain_memgdata_s${S}_${RUN_TAG}.out"
  echo "--- seed $S ---" | tee -a "$OUT"
  env -u PYTHONPATH -u PYTHONHOME PYTHONPATH=. nice -n 19 ionice -c3 taskset -c 6,7 \
    .venv-gpu/bin/python3 -u lens/memg.py --steps 6000 --batch 32 --d 64 --layers 2 --heads 4 --seed "$S" \
    --n-rule-train 5000 > "$LOG" 2>&1
  RC=$?
  OUTCOME=$(grep -m1 'OUTCOME:' "$LOG" | sed 's/.*OUTCOME: //')
  if [ -z "$OUTCOME" ]; then echo "  seed $S CRASHED rc=$RC" | tee -a "$OUT"; tail -4 "$LOG" | tee -a "$OUT"; exit 1; fi
  grep -E '^rule accuracy|^fact accuracy|step 6000/6000|OUTCOME' "$LOG" | tee -a "$OUT"
done
echo "MEMG-DATA-REST COMPLETE" | tee -a "$OUT"
