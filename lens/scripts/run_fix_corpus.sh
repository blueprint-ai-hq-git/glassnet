#!/bin/bash
# repair the training corpus with the verified calculator: correct every provably-wrong stated sum, leave everything else untouched,
# never delete a row, never touch a benchmark. gate: re-audit the output and require zero provably-wrong statements.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)" || exit 1
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
export OMP_NUM_THREADS=2
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/fix_corpus.py
echo "FIX-CORPUS EXIT=$?"
