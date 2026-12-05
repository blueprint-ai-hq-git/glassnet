#!/usr/bin/env bash
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"   # resolved from this file, no machine path
# Why is the readable arm narrow? Bias vs concepts vs both. Predictions: lens/runs/DIVERSITY-DIAGNOSIS-PREDICTIONS.txt
set -uo pipefail
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
OUT=lens/runs/DIVERSITY-DIAGNOSIS.txt
: > "$OUT"
if pgrep -x sober >/dev/null || pgrep -x RobloxPlayer >/dev/null || pgrep -x cs2 >/dev/null; then
  echo "SKIP: a game is running" | tee -a "$OUT"; exit 0
fi
for CK in nodirect_d512_s0 directctl_d512_s0; do
  echo "=== $CK ===" | tee -a "$OUT"
  taskset -c 2,3 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/diversity_diagnosis.py     --ckpt "lens/runs/chat/${CK}_best.npz" --positions 2000     --out "lens/runs/DIVERSITY-${CK}.json" > "logs/div_${CK}.tmp" 2>&1
  rc=$?
  grep -vE '^cached:' "logs/div_${CK}.tmp" | tee -a "$OUT"
  if [ "$rc" -ne 0 ]; then echo "ARM FAILED rc=$rc ($CK)" | tee -a "$OUT"; exit 1; fi
done
echo "DIVERSITY-DIAGNOSIS COMPLETE" | tee -a "$OUT"
