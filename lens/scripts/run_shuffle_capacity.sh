#!/bin/bash
# CAN THE READABLE MODEL MEMORISE AT ALL? The shuffled-label control, 7,500 images (12.5%), three seeds, 24 epochs.
# PREDICTION WRITTEN BEFORE THE RUN (2026-12-03 13:20): if the architecture has the capacity to store examples, training accuracy on shuffled labels climbs well
# above the 10 percent chance level; the ladder result says it does not NEED to memorise, which is a different claim from being unable to. Either outcome is
# informative and neither is a model result.
set -uo pipefail
ROOT="${GLASSNET_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$ROOT" || exit 2
unset PYTHONPATH PYTHONHOME
PY="$ROOT/.venv-gpu/bin/python3"; [ -x "$PY" ] || PY=python3
"$PY" -c "import numpy" 2>/dev/null || { echo "REFUSING: no numpy" >&2; exit 3; }
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
LOG="$ROOT/lens/runs/image/SHUFFLE-CAPACITY-LOG.txt"
rm -f "$ROOT/lens/runs/image/SHUFFLE-CAPACITY-DONE"
echo "=== shuffled-label capacity control start $(date '+%F %T') ===" >> "$LOG"
for s in 0 1 2; do
    echo "--- shuffle seed=$s $(date '+%F %T')" >> "$LOG"
    nice -n 19 ionice -c3 "$PY" lens/scripts/train_image.py --train-n 7500 --seed "$s" --epochs 24 --patch-relu --shuffle-labels         --out "shufflecap_s${s}" >> "$LOG" 2>&1
    echo "EXIT=$? seed=$s $(date '+%F %T')" >> "$LOG"
done
echo "=== capacity control COMPLETE $(date '+%F %T') ===" >> "$LOG"
printf 'complete %s\n' "$(date '+%F %T')" > "$ROOT/lens/runs/image/SHUFFLE-CAPACITY-DONE"
