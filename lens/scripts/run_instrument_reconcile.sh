#!/usr/bin/env bash
# INSTRUMENT RECONCILE: hand-built numpy path vs the real model forward on identical windows.
# Predictions: lens/runs/INSTRUMENT-RECONCILE-PREDICTIONS.txt
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
OUT=lens/runs/INSTRUMENT-RECONCILE.txt
: > "$OUT"
G="env -u PYTHONPATH -u PYTHONHOME taskset -c 0,1 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/instrument_reconcile.py"
for CK in lens/runs/chat/nodirect1024_wide60_lam1.0_data2m_e12_s0_best.npz \
          lens/runs/chat/direct1024long_s0_best.npz; do
  echo "############ $(basename "$CK")" | tee -a "$OUT"
  $G "$CK" 24 2>&1 | grep -vE '^cached:' | tee -a "$OUT"
  rc=${PIPESTATUS[0]}
  if [ "$rc" -ne 0 ]; then echo "RECONCILE FAILED rc=$rc" | tee -a "$OUT"; echo "INSTRUMENT-RECONCILE FAILED" | tee -a "$OUT"; exit 1; fi
done
echo "INSTRUMENT-RECONCILE COMPLETE" | tee -a "$OUT"
