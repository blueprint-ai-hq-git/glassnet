#!/bin/bash
# re-measure the chain target with the notation normaliser (currency signs, <<>> annotation blocks, implicit multiplication).
# prediction terminus >= 60.00% (was 45.19%); falsifier < 50.00%.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)" || exit 1
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
export OMP_NUM_THREADS=2
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/build_chain_data.py
echo "CHAINDATA2 EXIT=$?"
