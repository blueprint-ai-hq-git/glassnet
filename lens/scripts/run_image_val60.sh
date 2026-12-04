#!/bin/bash
# HONEST 60-EPOCH RUN: a validation split chooses the checkpoint, the test set is read once.
# The 60-epoch run peaked at epoch 48/48/58 measured ON THE TEST SET, which is leakage; 87.73 was therefore not publishable. This reruns with 5,000 examples
# held out of TRAINING for checkpoint selection, so the peak can be claimed without touching the 10,000 test images.
# PREDICTION WRITTEN BEFORE THE RUN (2026-12-03 17:20): the validation-selected test score lands above the 86.24 final-epoch figure and below the 87.73
# test-selected peak, because selection on validation is honest but noisier than selection on the thing you report.
set -uo pipefail
ROOT="${GLASSNET_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$ROOT" || exit 2
unset PYTHONPATH PYTHONHOME
PY="$ROOT/.venv-gpu/bin/python3"; [ -x "$PY" ] || PY=python3
"$PY" -c "import numpy" 2>/dev/null || { echo "REFUSING: no numpy" >&2; exit 3; }
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
LOG="$ROOT/lens/runs/image/VALSPLIT-LOG.txt"
rm -f "$ROOT/lens/runs/image/VALSPLIT-DONE"
echo "=== validation-split 60-epoch run start $(date '+%F %T') ===" >> "$LOG"
for s in 0 1 2; do
    echo "--- seed=$s $(date '+%F %T')" >> "$LOG"
    nice -n 19 ionice -c3 "$PY" lens/scripts/train_image.py --train-n 60000 --val-n 5000 --seed "$s" --epochs 60 --patch-relu --out "img_val60_s${s}" >> "$LOG" 2>&1
    echo "EXIT=$? seed=$s $(date '+%F %T')" >> "$LOG"
done
echo "=== COMPLETE $(date '+%F %T') ===" >> "$LOG"
printf 'complete %s\n' "$(date '+%F %T')" > "$ROOT/lens/runs/image/VALSPLIT-DONE"
