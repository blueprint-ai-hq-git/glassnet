#!/usr/bin/env bash
# RE-MEASURE GENERATION through the real model forward (lens.load + net.forward). Replaces the withdrawn hand-built path.
# Predictions BEFORE the run: lens/runs/GENERATION-REAL-PREDICTIONS.txt
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
OUT=lens/runs/GENERATION-REAL.txt
: > "$OUT"
G="env -u PYTHONPATH -u PYTHONHOME taskset -c 0,1 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/chat_generate_real.py"
for CK in lens/runs/chat/nodirect1024_wide60_lam1.0_data2m_e12_s0_best.npz \
          lens/runs/chat/nodirect1024wide60_s0_best.npz \
          lens/runs/chat/direct1024long_s0_best.npz; do
  echo "############ $(basename "$CK") greedy" | tee -a "$OUT"
  $G --ckpt "$CK" --prompts 24 --gen 24 --mode greedy 2>&1 | grep -vE '^cached:' | tee -a "$OUT"
  rc=${PIPESTATUS[0]}
  if [ "$rc" -ne 0 ]; then echo "MEASUREMENT FAILED rc=$rc" | tee -a "$OUT"; echo "GENERATION-REAL FAILED" | tee -a "$OUT"; exit 1; fi
done
echo "GENERATION-REAL COMPLETE" | tee -a "$OUT"
