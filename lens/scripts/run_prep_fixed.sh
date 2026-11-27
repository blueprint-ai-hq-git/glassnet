#!/bin/bash
# prepare tokens from the CORRECTED corpus, same tokenizer settings as v2, into its own directory so v2 is left intact.
# this exists because the audit found 82,072 provably-wrong arithmetic statements in the training text.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)" || exit 1
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
export OMP_NUM_THREADS=2
export MATH_SRC="$ROOT/data/math/corrected/MetaMathQA-395K-corrected.jsonl"
export MATH_OUT="$ROOT/data/math/prepared_fixed"
export MATH_N="${MATH_N:-150000}"
echo "=== preparing tokens from the CORRECTED corpus ==="; date '+%H:%M:%S'
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/prep_math_corpus.py
echo "PREP EXIT=$?"; date '+%H:%M:%S'; touch lens/runs/PREP-FIXED-DONE
