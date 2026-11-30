#!/bin/bash
# SELECTIVITY ARM - launcher. Real training: 3 penalties x 3 seeds, everything else the shipped configuration.
# Refuses rather than silently downgrading if the interpreter is missing.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)" || exit 1
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
PY="${GLASSNET_PY:-the project disk/.venv-gpu/bin/python3}"
[ -x "$PY" ] || { echo "REFUSING: no interpreter at $PY" >&2; exit 2; }
nice -n 19 ionice -c 3 "$PY" "$ROOT/tools/train_selectivity_arm.py"
