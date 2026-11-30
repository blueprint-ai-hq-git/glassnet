#!/bin/bash
# WHERE DOES THE GPU START TO PAY? Walks the model up in width on both backends.
# The first version of this launcher looked for .venv-gpu inside the public tree, did not find it, and silently fell back to the system python,
# which has no cupy - so the GPU half of the sweep never ran and the unit died after the first CPU point. A missing GPU-capable interpreter must
# stop the job, not downgrade it to a backend that cannot answer the question.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)" || exit 1
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
PY="${GLASSNET_PY:-the project disk/.venv-gpu/bin/python3}"
if [ ! -x "$PY" ]; then
  echo "REFUSING: no GPU-capable interpreter at $PY - the whole question is the cupy path" >&2
  exit 2
fi
"$PY" -c "import cupy" 2>/dev/null || { echo "REFUSING: $PY has no cupy, so the GPU half cannot be measured" >&2; exit 2; }
nice -n 19 ionice -c 3 "$PY" "$ROOT/tools/gpu_crossover.py"
