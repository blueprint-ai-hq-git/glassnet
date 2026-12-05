#!/usr/bin/env bash
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"   # resolved from this file, no machine path
# Same share distribution on the d1024 checkpoint. Predictions: lens/runs/EXPLAIN-SHARE-SCALE-PREDICTIONS.txt.
set -uo pipefail
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
if pgrep -x sober >/dev/null || pgrep -x RobloxPlayer >/dev/null || pgrep -x cs2 >/dev/null; then
  echo "SKIP: a game is running"; exit 0
fi
taskset -c 2,3 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/explain_share_distribution.py   --ckpt lens/runs/chat/exposure_d1024_e9_s0_best.npz --windows 200   --out-json lens/runs/EXPLAIN-SHARE-DISTRIBUTION-d1024.json 2>&1 | tee lens/runs/EXPLAIN-SHARE-DISTRIBUTION-d1024.txt
