#!/bin/bash
# IMAGE ACCURACY PUSH: 60 epochs instead of 24, full 60,000 images, three seeds, same architecture.
# WHY THIS LEVER: the memorisation controls show the model barely fits random labels even at 200 epochs, so training longer is not expected to memorise; the ladder
# showed the gap to the plain control WIDENS with more data, so more passes over the full data is the cheapest honest accuracy lever. One change only.
# PREDICTION WRITTEN BEFORE THE RUN (2026-12-03 17:05): held-out readable accuracy rises above the 86.24 +-0.50 seen at 24 epochs, and the plain control rises too,
# so the readable-minus-plain gap stays positive. If readable instead falls, longer training hurts and that gets published as a miss.
set -uo pipefail
ROOT="${GLASSNET_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$ROOT" || exit 2
unset PYTHONPATH PYTHONHOME
PY="$ROOT/.venv-gpu/bin/python3"; [ -x "$PY" ] || PY=python3
"$PY" -c "import numpy" 2>/dev/null || { echo "REFUSING: no numpy" >&2; exit 3; }
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
LOG="$ROOT/lens/runs/image/EP60-LOG.txt"
rm -f "$ROOT/lens/runs/image/EP60-DONE"
echo "=== 60-epoch image accuracy push start $(date '+%F %T') ===" >> "$LOG"
for s in 0 1 2; do
    echo "--- seed=$s $(date '+%F %T')" >> "$LOG"
    nice -n 19 ionice -c3 "$PY" lens/scripts/train_image.py --train-n 60000 --seed "$s" --epochs 60 --patch-relu --out "img_ep60_s${s}" >> "$LOG" 2>&1
    echo "EXIT=$? seed=$s $(date '+%F %T')" >> "$LOG"
done
echo "=== COMPLETE $(date '+%F %T') ===" >> "$LOG"
printf 'complete %s\n' "$(date '+%F %T')" > "$ROOT/lens/runs/image/EP60-DONE"
