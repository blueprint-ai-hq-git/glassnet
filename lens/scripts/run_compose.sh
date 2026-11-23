#!/bin/bash
# CAN IT DO "2 + 2 x 4" WHEN IT ONLY EVER LEARNED SINGLE OPERATIONS? (2026-11-23 07:20)
#
# ONE model, four operators given as a token, trained ONLY on single binary operations. It is never shown two operators in one
# expression. To evaluate a two-operator expression the SAME model is applied twice, writing its intermediate answer in between -
# the written-working discovery applied to arithmetic chaining. Precedence is handled by the caller, exactly as a calculator shell does.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN:
#   P1 every single operation >= 90% exact on 500 held-out problems.
#   P2 composition (two-operator expressions never trained on) >= 80% exact.
# FALSIFIER: composition < 50% while single operations pass -> four separate procedures that cannot be chained, and the claim narrows.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
RUN_TAG=${RUN_TAG:-$(date +%Y%m%d-%H%M)}
OUT=lens/runs/COMPOSE-${RUN_TAG}.txt
: >> "$OUT"
echo "=== one model, four operators, then unseen two-operator expressions $(date '+%F %T') ===" | tee -a "$OUT"
for S in 0 1; do
  LOG="lens/runs/chain_compose_s${S}_${RUN_TAG}.out"
  echo "--- seed $S ---" | tee -a "$OUT"
  env -u PYTHONPATH -u PYTHONHOME PYTHONPATH=. nice -n 19 ionice -c3 taskset -c 6,7 \
    .venv-gpu/bin/python3 -u lens/compose.py --steps 8000 --batch 32 --d 64 --layers 2 --heads 4 \
    --lr 0.02 --seed "$S" --n-eval 500 > "$LOG" 2>&1
  RC=$?
  if ! grep -q 'RESULT composition' "$LOG"; then echo "  CRASHED rc=$RC" | tee -a "$OUT"; tail -4 "$LOG" | tee -a "$OUT"; continue; fi
  grep -E 'model: .*parameters' "$LOG" | head -1 | tee -a "$OUT"
  grep -E 'op [0-9]+:|RESULT|^P1 |^P2 |OUTCOME' "$LOG" | tee -a "$OUT"
done
echo "COMPOSE-AUTO COMPLETE" | tee -a "$OUT"
cp "$OUT" lens/runs/COMPOSE-DONE
