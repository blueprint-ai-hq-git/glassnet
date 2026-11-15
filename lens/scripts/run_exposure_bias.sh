#!/usr/bin/env bash
# EXPOSURE-BIAS TEST: true context vs the model's own generated context, scored against the same true targets. No training.
# Predictions written BEFORE this ran: lens/runs/EXPOSURE-BIAS-PREDICTIONS.txt
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
OUT=lens/runs/EXPOSURE-BIAS.txt
: > "$OUT"
G="env -u PYTHONPATH -u PYTHONHOME taskset -c 0,1 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/exposure_bias_test.py"
for CK in lens/runs/chat/nodirect1024_wide60_lam1.0_data2m_e12_s0_best.npz \
          lens/runs/chat/nodirect1024_wide60_lam1.0_data2m_s0_best.npz \
          lens/runs/chat/direct1024long_s0_best.npz; do
  echo "############ $(basename "$CK")" | tee -a "$OUT"
  $G "$CK" 24 24 2>&1 | grep -vE '^cached:' | tee -a "$OUT"
  rc=${PIPESTATUS[0]}
  if [ "$rc" -ne 0 ]; then echo "MEASUREMENT FAILED rc=$rc" | tee -a "$OUT"; echo "EXPOSURE-BIAS FAILED" | tee -a "$OUT"; exit 1; fi
done
echo "EXPOSURE-BIAS COMPLETE" | tee -a "$OUT"
