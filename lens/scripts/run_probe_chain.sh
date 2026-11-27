#!/bin/bash
# print RAW generations from the chain-trained checkpoint. no scoring, no filtering.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)" || exit 1
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
export OMP_NUM_THREADS=2
export CHAT_DATA_DIR="$ROOT/data/math/prepared_chains"
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/probe_chain_gen.py
echo "PROBE EXIT=$?"
