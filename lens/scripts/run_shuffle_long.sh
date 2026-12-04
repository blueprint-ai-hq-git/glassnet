#!/bin/bash
# CAN IT MEMORISE GIVEN EIGHT TIMES THE TIME? This closes the limit published at 13:19: the shuffled-label capacity control stopped at 24 epochs, so
# "cannot fit random labels" was measured under a short budget and impossibility was not proven. Same 7,500 images, same permuted labels, same architecture,
# 200 epochs, three seeds.
# PREDICTION WRITTEN BEFORE THE RUN (2026-12-03 14:05): if capacity exists but needs more time, shuffled-label TRAINING accuracy climbs above 25 percent by
# epoch 200 (chance is 10 percent; the 24-epoch figure was 12.20 percent). If it stays near 12 percent at 200 epochs, the limit I published can be closed
# properly. Either way this is a capacity control, never an accuracy result.
set -uo pipefail
ROOT="${GLASSNET_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$ROOT" || exit 2
unset PYTHONPATH PYTHONHOME
PY="$ROOT/.venv-gpu/bin/python3"; [ -x "$PY" ] || PY=python3
"$PY" -c "import numpy" 2>/dev/null || { echo "REFUSING: no numpy" >&2; exit 3; }
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
LOG="$ROOT/lens/runs/image/SHUFFLE-LONG-LOG.txt"
rm -f "$ROOT/lens/runs/image/SHUFFLE-LONG-DONE"
echo "=== 200-epoch shuffled-label capacity control start $(date '+%F %T') ===" >> "$LOG"
for s in 0 1 2; do
    echo "--- seed=$s $(date '+%F %T')" >> "$LOG"
    nice -n 19 ionice -c3 "$PY" lens/scripts/train_image.py --train-n 7500 --seed "$s" --epochs 200 --patch-relu --shuffle-labels \
        --out "shufflelong_s${s}" >> "$LOG" 2>&1
    echo "EXIT=$? seed=$s $(date '+%F %T')" >> "$LOG"
done
echo "=== COMPLETE $(date '+%F %T') ===" >> "$LOG"
printf 'complete %s\n' "$(date '+%F %T')" > "$ROOT/lens/runs/image/SHUFFLE-LONG-DONE"
