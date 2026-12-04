#!/usr/bin/env bash
# PARAMETER EFFICIENCY SWEEP (2026-12-04)
#
# Question he asked: how does the readable model compare with a normal model of the SAME SIZE, across sizes, trained on this machine?
#
# Design, one variable at a time: the width D changes, everything else is fixed (16 epochs, 55,000 training images, 5,000 held out for
# choosing the stopping epoch, same lr, same batch, same seed). Every run trains BOTH arms inside itself - the readable model and a plain
# 784 -> h -> 10 control whose hidden width is chosen to match the readable model's parameter count - so no cross-run comparison is needed
# and the two arms see the identical data order.
#
# Report contract: for each size, the held-out accuracy of both arms at the same epoch budget, with 3 seeds, and the parameter counts the
# trainer printed. Nothing is claimed unless all 3 seeds finish; a size with fewer than 3 seeds is reported as incomplete, not as a result.
set -uo pipefail
ROOT="${GLASSNET_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$ROOT" || exit 2
unset PYTHONPATH PYTHONHOME
PY="$ROOT/.venv-gpu/bin/python3"; [ -x "$PY" ] || PY=python3
"$PY" -c "import numpy" 2>/dev/null || { echo "REFUSING: no numpy in $PY" >&2; exit 3; }
"$PY" -m py_compile lens/scripts/train_image.py || { echo "REFUSING: trainer does not compile" >&2; exit 4; }
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4

LOG="$ROOT/lens/runs/image/PARAM-SWEEP-LOG.txt"
DONE="$ROOT/lens/runs/image/PARAM-SWEEP-DONE"
mkdir -p "$ROOT/lens/runs/image"
rm -f "$DONE"
echo "=== parameter-efficiency sweep start $(date '+%F %T') ===" >> "$LOG"

SIZES="24 32 40 56 80 112"
SEEDS="0 1 2"
EPOCHS=16

for D in $SIZES; do
  for S in $SEEDS; do
    # provenance: the artefact name carries size and seed, so a re-run can never overwrite a result
    TAG="psweep_d${D}_s${S}"
    echo "--- D=$D seed=$S start $(date '+%F %T')" >> "$LOG"
    nice -n 19 ionice -c 3 "$PY" lens/scripts/train_image.py \
        --d "$D" --epochs "$EPOCHS" --seed "$S" --train-n 55000 --val-n 5000 \
        --patch-relu --out "$TAG" >> "$LOG" 2>&1
    rc=$?
    echo "--- D=$D seed=$S exit=$rc end $(date '+%F %T')" >> "$LOG"
    [ $rc -ne 0 ] && echo "--- D=$D seed=$S FAILED (rc=$rc)" >> "$LOG"
  done
done

echo "=== parameter-efficiency sweep COMPLETE $(date '+%F %T') ===" >> "$LOG"
touch "$DONE"
