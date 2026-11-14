#!/usr/bin/env bash
# Is the next-token signal buried under the <unk> column, or absent? Predictions: lens/runs/READOUT-FIX-PREDICTIONS.txt
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
OUT=lens/runs/READOUT-FIX-PROBE.txt
: > "$OUT"
if pgrep -x sober >/dev/null || pgrep -x RobloxPlayer >/dev/null || pgrep -x cs2 >/dev/null; then
  echo "SKIP: a game is running" | tee -a "$OUT"; exit 0
fi
for CK in exposure_d512_e9_s0 exposure_d1024_e9_s0; do
  echo "=== $CK ===" | tee -a "$OUT"
  taskset -c 2,3 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/readout_fix_probe.py     --ckpt "lens/runs/chat/${CK}_best.npz" --positions 2000     --out "lens/runs/READOUT-FIX-${CK}.json" > "logs/readout_${CK}.tmp" 2>&1
  rc=$?
  grep -vE '^cached:' "logs/readout_${CK}.tmp" | tee -a "$OUT"
  if [ "$rc" -ne 0 ]; then
    echo "ARM FAILED rc=$rc for ${CK}" | tee -a "$OUT"; echo "READOUT-FIX FAILED" | tee -a "$OUT"; exit 1
  fi
done
echo "READOUT-FIX COMPLETE" | tee -a "$OUT"
