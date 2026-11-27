#!/bin/bash
# the asking side: a deterministic tool that finds expressions in free text and evaluates them with the verified cells.
# refusals (multi-digit divisor, negative subtraction, inexact division) are labelled, never guessed.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)" || exit 1
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/calc_tool.py
echo "CALC-TOOL EXIT=$?"
