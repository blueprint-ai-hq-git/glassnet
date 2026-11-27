#!/bin/bash
# tokenise the verified chain corpus with the same tokenizer settings as every maths arm, into its own directory.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)" || exit 1
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
export OMP_NUM_THREADS=2
export MATH_SRC="$ROOT/data/math/chains/chain_corpus.json"
export MATH_OUT="$ROOT/data/math/prepared_chains"
export MATH_N="97925"
echo "=== tokenising the VERIFIED chain corpus ==="; date '+%H:%M:%S'
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/prep_math_corpus.py
echo "PREP-CHAIN EXIT=$?"; date '+%H:%M:%S'; touch lens/runs/PREP-CHAINS-DONE
