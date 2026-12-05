#!/usr/bin/env bash
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"   # resolved from this file, no machine path
# What does the direct pathway cost at inference? Both widths, same instrument, no training.
# Predictions: lens/runs/DIRECT-PATH-COST-PREDICTIONS.txt
set -uo pipefail
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
OUT=lens/runs/DIRECT-PATH-COST-ALL.txt
: > "$OUT"
if pgrep -x sober >/dev/null || pgrep -x RobloxPlayer >/dev/null || pgrep -x cs2 >/dev/null; then
  echo "SKIP: a game is running" | tee -a "$OUT"; exit 0
fi
for CK in exposure_d512_e9_s0 exposure_d1024_e9_s0; do
  echo "=== $CK ===" | tee -a "$OUT"
  taskset -c 2,3 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/direct_path_cost.py     --ckpt "lens/runs/chat/${CK}_best.npz" --positions 2000     --out "lens/runs/DIRECT-PATH-COST-${CK}.json" 2>&1 | grep -vE '^cached:' | tee -a "$OUT"
done
echo "DIRECT-PATH-COST COMPLETE" | tee -a "$OUT"
