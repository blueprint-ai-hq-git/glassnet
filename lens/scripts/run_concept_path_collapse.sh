#!/usr/bin/env bash
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"   # resolved from this file, no machine path
# Why is the concept-only accuracy identical at both widths? Compare it with the bias alone.
# Predictions: lens/runs/CONCEPT-PATH-COLLAPSE-PREDICTIONS.txt
set -uo pipefail
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
OUT=lens/runs/CONCEPT-PATH-COLLAPSE.txt
: > "$OUT"
if pgrep -x sober >/dev/null || pgrep -x RobloxPlayer >/dev/null || pgrep -x cs2 >/dev/null; then
  echo "SKIP: a game is running" | tee -a "$OUT"; exit 0
fi
for CK in exposure_d512_e9_s0 exposure_d1024_e9_s0; do
  echo "=== $CK ===" | tee -a "$OUT"
  taskset -c 2,3 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/concept_path_collapse.py     --ckpt "lens/runs/chat/${CK}_best.npz" --positions 2000     --out "lens/runs/CONCEPT-PATH-COLLAPSE-${CK}.json" 2>&1 | grep -vE '^cached:' | tee -a "$OUT"
done
echo "CONCEPT-PATH-COLLAPSE COMPLETE" | tee -a "$OUT"
