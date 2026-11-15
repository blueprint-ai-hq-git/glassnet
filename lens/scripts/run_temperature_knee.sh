#!/usr/bin/env bash
# TEMPERATURE KNEE: three seeds x four temperatures, generation through the REAL forward. Predictions: lens/runs/TEMPERATURE-KNEE-PREDICTIONS.txt
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
OUT=lens/runs/TEMPERATURE-KNEE-FULL.txt
: > "$OUT"
G="env -u PYTHONPATH -u PYTHONHOME taskset -c 0,1 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/chat_generate_real.py"
if pgrep -x cs2 >/dev/null; then echo "SKIP: cs2 is running" | tee -a "$OUT"; exit 0; fi
for SEED in 0 1 2; do
  CK="lens/runs/chat/nodirect1024_wide60_lam1.0_data4m_e12_s${SEED}_best.npz"
  [ -f "$CK" ] || { echo "MISSING $CK" | tee -a "$OUT"; echo "TEMPERATURE-KNEE FAILED" | tee -a "$OUT"; exit 1; }
  for T in 0.5 0.6 0.7 0.9; do
    echo "############ seed $SEED T=$T" | tee -a "$OUT"
    $G --ckpt "$CK" --prompts 24 --gen 24 --mode sample --temp "$T" 2>&1 | grep -vE '^cached:|^   G: ' | tee -a "$OUT"
    rc=${PIPESTATUS[0]}
    if [ "$rc" -ne 0 ]; then echo "MEASUREMENT FAILED rc=$rc" | tee -a "$OUT"; echo "TEMPERATURE-KNEE FAILED" | tee -a "$OUT"; exit 1; fi
  done
done
echo "TEMPERATURE-KNEE-RERUN COMPLETE" | tee -a "$OUT"
