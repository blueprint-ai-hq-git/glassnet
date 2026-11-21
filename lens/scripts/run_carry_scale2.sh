#!/bin/bash
# DIGIT-WIDTH BOUNDARY, SECOND ATTEMPT AFTER A DECODE-OFFSET BUG (2026-11-21 14:52)
#
# WHAT THE FIRST ATTEMPT ACTUALLY SHOWED: 0.0% at 4 and 5 digits, but the printed examples gave it away -
#   got=(11, 20, 5, 1, 7, 0, 3, 0) for want=(5, 1, 7, 0, 3, 0, 6, 0)
# 11 is the NOISE token id and 20 is DELIM, and everything after them is the CORRECT answer shifted by two positions. OUT_START had been
# left at its 2-digit value while N_IN grew, so supervision and decoding both pointed two tokens early. The model was right; the ruler was
# wrong. Fixed, and the gate now prints an example that must not begin with a noise or DELIM id.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN (unchanged):
#   P1 4-digit width: >= 80% exact on train-sample pairs and >= 50% on HELD-OUT pairs.
#   P2 5-digit width: same bars.
# FALSIFIER: a width below 20% held-out with a CORRECT ruler is a real boundary and goes in the record as one.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
RUN_TAG=${RUN_TAG:-$(date +%Y%m%d-%H%M)}
OUT=lens/runs/CARRY-SCALE2-${RUN_TAG}.txt
: >> "$OUT"
echo "=== digit-width boundary, corrected ruler: 4 then 5 digits, $(date '+%F %T') ===" | tee -a "$OUT"
for D in 4 5; do
  LOG="lens/runs/chain_scale2_d${D}_${RUN_TAG}.out"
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
echo "CARRY-SCALE2 COMPLETE" | tee -a "$OUT"
