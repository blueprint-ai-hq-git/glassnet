#!/bin/bash
# render the verified chains into the corpus shape the existing trainer already reads. one variable changed: the data.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)" || exit 1
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
export OMP_NUM_THREADS=2
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/build_chain_corpus.py
echo "CHAINCORPUS EXIT=$?"
