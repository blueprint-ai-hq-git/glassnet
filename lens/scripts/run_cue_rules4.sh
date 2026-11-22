#!/bin/bash
# queue item: run_cue_rules4 (CUE-RULES4)
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
OUT=lens/runs/CUE-RULES4-$(date +%Y%m%d-%H%M).txt
: >> "$OUT"
echo "=== CUE-RULES4 $(date '+%F %T') ===" | tee -a "$OUT"
for S in 0 1 2; do
  LOG="lens/runs/chain_CUE-RULES4_s${S}_$(date +%H%M).out"
  echo "--- seed $S ---" | tee -a "$OUT"
  env -u PYTHONPATH -u PYTHONHOME PYTHONPATH=. nice -n 19 ionice -c3 taskset -c 6,7 \
    .venv-gpu/bin/python3 -u lens/explain_emit.py --task cuechoose4 --steps 6000 --batch 32 --d 64 --layers 2 --heads 4 \
    --lr 0.02 --seed "$S" --n-eval 200 > "$LOG" 2>&1
  RC=$?
  if ! grep -q 'RESULT' "$LOG"; then echo "  seed $S CRASHED rc=$RC" | tee -a "$OUT"; tail -4 "$LOG" | tee -a "$OUT"; continue; fi
  grep -E 'RESULT|CONSISTENCY|^P1 |^P2 |^P3 |OUTCOME' "$LOG" | tee -a "$OUT"
done
echo "CUE-RULES4 COMPLETE" | tee -a "$OUT"
cp "$OUT" lens/runs/CUE-RULES4-DONE
