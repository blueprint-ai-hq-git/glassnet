#!/bin/bash
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)" || exit 1
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
export OMP_NUM_THREADS=2
export MATH_SRC="$ROOT/data/math/chains/chain_corpus_ref.json"
export MATH_OUT="$ROOT/data/math/prepared_ref"
export MATH_N="46837"
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/prep_math_corpus.py
echo "PREP-REF EXIT=$?"
