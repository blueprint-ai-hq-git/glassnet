#!/bin/bash
# SELECTIVE SIGNAL, HELD-OUT-FITTED - launcher. Machine-independent; refuses if the interpreter has no numpy.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)" || exit 1
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
PY="${GLASSNET_PY:-}"
if [ -z "$PY" ]; then
  for cand in "$ROOT/.venv-gpu/bin/python3" "$ROOT/.venv/bin/python3"; do
    [ -x "$cand" ] && PY="$cand" && break
  done
fi
[ -n "$PY" ] || PY="$(command -v python3)"
[ -n "$PY" ] || { echo "REFUSING: no python3 on PATH" >&2; exit 2; }
"$PY" -c "import numpy" 2>/dev/null || { echo "REFUSING: $PY cannot import numpy" >&2; exit 2; }
echo "interpreter: $PY"
nice -n 19 ionice -c 3 "$PY" "$ROOT/tools/check_selective_signal_cv.py"
