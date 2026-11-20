#!/usr/bin/env bash
# SHIPPED VERIFICATION: explanation exactness + concept-name honesty on the three checkpoints that actually ship.
# Predictions BEFORE the run: lens/runs/SHIPPED-VERIFY-PREDICTIONS.txt
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
OUT=lens/runs/SHIPPED-VERIFY.txt
: > "$OUT"
export CHAT_DATA_DIR="$PWD/data/chat/prepared_mix_ctrl_honest"
export TC_CONCEPTS=chat_concepts_wide60
if pgrep -x cs2 >/dev/null; then echo "SKIP: cs2 is running" | tee -a "$OUT"; exit 0; fi
for SEED in 0 1 2; do
  CK="lens/runs/chat/nodirect1024_wide60_lam1.0_data4m_e12_s${SEED}_best.npz"
  [ -f "$CK" ] || { echo "MISSING $CK" | tee -a "$OUT"; echo "SHIPPED-VERIFY FAILED" | tee -a "$OUT"; exit 1; }
  echo "############ seed $SEED explanation exactness" | tee -a "$OUT"
  taskset -c 0,1 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/explain_exactness.py --ckpt "$CK" --windows 100 2>&1 | grep -vE '^cached:' | tee -a "$OUT"
  rc=${PIPESTATUS[0]}
  if [ "$rc" -ne 0 ]; then echo "EXPLAIN CHECK FAILED seed $SEED rc=$rc" | tee -a "$OUT"; echo "SHIPPED-VERIFY FAILED" | tee -a "$OUT"; exit 1; fi
  echo "############ seed $SEED concept-name honesty (held-out synonyms)" | tee -a "$OUT"
  taskset -c 0,1 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/chat_concept_independent_audit.py \
    --ckpt "$CK" --windows 4000 --device cpu --out "lens/runs/SHIPPED-HONESTY-s${SEED}.txt" 2>&1 \
    | grep -E 'median trained|median held|below 0.60|tested' | tee -a "$OUT"
  rc2=${PIPESTATUS[0]}
  if [ "$rc2" -ne 0 ]; then echo "HONESTY CHECK FAILED seed $SEED rc=$rc2" | tee -a "$OUT"; echo "SHIPPED-VERIFY FAILED" | tee -a "$OUT"; exit 1; fi
  echo "############ seed $SEED trainer's own audit (read from the log, not recomputed)" | tee -a "$OUT"
  grep -E '\-> [0-9]+/[0-9]+ pass' "logs/exposure/nodirect1024_wide60_lam1.0_data4m_e12_s${SEED}.log" | tail -1 | tee -a "$OUT"
done
echo "SHIPPED-VERIFY COMPLETE" | tee -a "$OUT"
