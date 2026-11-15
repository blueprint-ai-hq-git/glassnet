#!/usr/bin/env bash
# DECODING CONTROLS, re-measured through the REAL forward, three seeds, four decoders. Predictions: lens/runs/DECODING-REAL-PREDICTIONS.txt
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
OUT=lens/runs/DECODING-REAL.txt
: > "$OUT"
G="env -u PYTHONPATH -u PYTHONHOME taskset -c 0,1 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/chat_generate_real.py"
if pgrep -x cs2 >/dev/null; then echo "SKIP: cs2 is running" | tee -a "$OUT"; exit 0; fi
for SEED in 0 1 2; do
  CK="lens/runs/chat/nodirect1024_wide60_lam1.0_data4m_e12_s${SEED}_best.npz"
  [ -f "$CK" ] || { echo "MISSING $CK" | tee -a "$OUT"; echo "DECODING-REAL FAILED" | tee -a "$OUT"; exit 1; }
  echo "############ seed $SEED A: greedy, no controls" | tee -a "$OUT"
  $G --ckpt "$CK" --prompts 24 --gen 24 --mode greedy 2>&1 | grep -vE '^cached:|^   G: ' | tee -a "$OUT"
  [ "${PIPESTATUS[0]}" -ne 0 ] && { echo "MEASUREMENT FAILED" | tee -a "$OUT"; echo "DECODING-REAL FAILED" | tee -a "$OUT"; exit 1; }
  echo "############ seed $SEED B: sample T=0.8" | tee -a "$OUT"
  $G --ckpt "$CK" --prompts 24 --gen 24 --mode sample 2>&1 | grep -vE '^cached:|^   G: ' | tee -a "$OUT"
  [ "${PIPESTATUS[0]}" -ne 0 ] && { echo "MEASUREMENT FAILED" | tee -a "$OUT"; echo "DECODING-REAL FAILED" | tee -a "$OUT"; exit 1; }
  echo "############ seed $SEED C: sample + top-k 50 + rep 1.3" | tee -a "$OUT"
  $G --ckpt "$CK" --prompts 24 --gen 24 --mode sample --top-k 50 --rep-pen 1.3 2>&1 | grep -vE '^cached:|^   G: ' | tee -a "$OUT"
  [ "${PIPESTATUS[0]}" -ne 0 ] && { echo "MEASUREMENT FAILED" | tee -a "$OUT"; echo "DECODING-REAL FAILED" | tee -a "$OUT"; exit 1; }
done
echo "DECODING-REAL COMPLETE" | tee -a "$OUT"
