#!/bin/bash
# the smart-memory gate experiment, launched through a script file as the rules require
set -uo pipefail
ROOT="${GLASSNET_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$ROOT" || exit 2
unset PYTHONPATH PYTHONHOME
PY="$ROOT/.venv-gpu/bin/python3"; [ -x "$PY" ] || PY=python3
"$PY" -c "import numpy" 2>/dev/null || { echo "REFUSING: no numpy" >&2; exit 3; }
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
LOG="$ROOT/lens/runs/image/GATE-MEMORY-LOG.txt"
echo "=== gate-memory experiment $(date '+%F %T') ===" > "$LOG"
nice -n 19 ionice -c3 "$PY" lens/scripts/gate_memory.py >> "$LOG" 2>&1
echo "EXIT=$? $(date '+%F %T')" >> "$LOG"
