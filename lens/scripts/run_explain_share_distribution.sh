#!/usr/bin/env bash
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"   # resolved from this file, no machine path
# Regression + distribution for the explain() change. Inference only. Predictions are not needed here: this is a
# verification run, not an experiment - it either reproduces the documented behaviour or it does not.
set -uo pipefail
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
if pgrep -x sober >/dev/null || pgrep -x RobloxPlayer >/dev/null || pgrep -x cs2 >/dev/null; then
  echo "SKIP: a game is running"; exit 0
fi
taskset -c 2,3 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/explain_share_distribution.py 2>&1 | tee lens/runs/EXPLAIN-SHARE-DISTRIBUTION.txt
