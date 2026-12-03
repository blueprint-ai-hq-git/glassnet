#!/bin/bash
# ROUND 28, C1 (rank 1): ONE ReLU in the front-end. Does the patch projection's linearity cause the names failure?
# The thinking phase ranked this first and named what did not exist first: a --patch-relu flag. It is now in lens/vision.py
# (VisionNet(..., patch_relu=False), default False so every checkpoint before today is reproduced byte for byte) and proven
# NOT to be a silent no-op: same seed, flag off vs on, parameters identical and concept activations differ by max 0.27371857.
# Control: lens/runs/image/fixc3_s{0,1,2}_ep24.npz, same d56 / patch14 / 24 epochs / lam 0.3, no shift augmentation.
# BARS, written before any number exists:
#   LINEARITY IS THE BLOCKER   the 13-name mean AUROC delta against the same-seed fixc3 value is positive at all three seeds
#                              and the 8-name control delta is not negative. Then the image model's default front-end changes.
#   LINEARITY IS NOT THE BLOCKER  the 13-name mean delta is zero or negative at two of three seeds. Then the default stays
#                              linear and the names failure has another cause, which the next round must name.
#   INVALID                    the control arm fails to reproduce its own stored AUROC set, meaning the harness moved.
set -uo pipefail
ROOT="${GLASSNET_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}" || exit 1
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
export PYTHONPATH="$ROOT:$ROOT/lens/scripts"
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3
PY="$ROOT/.venv-gpu/bin/python3"
[ -x "$PY" ] || PY="$(command -v python3)"
"$PY" -c "import numpy" 2>/dev/null || { echo "REFUSING: no numpy in interpreter" >&2; exit 2; }
TR="$ROOT/lens/scripts/train_image.py"
[ -f "$TR" ] || { echo "REFUSING: image trainer missing at $TR" >&2; exit 2; }
"$PY" -m py_compile "$TR" "$ROOT/lens/vision.py" || { echo "REFUSING: compile gate failed" >&2; exit 2; }
echo "=== ROUND 28 C1: ONE ReLU IN THE FRONT-END, 3 SEEDS ==="; date '+%F %H:%M:%S'
echo "control on disk: $(ls -1 lens/runs/image/fixc3_s0_ep24.npz 2>/dev/null || echo MISSING)"
for S in 0 1 2; do
  echo "--- seed $S relu6_s$S $(date '+%H:%M:%S')"
  nice -n 19 ionice -c3 "$PY" -u "$TR" --d 56 --patch 14 --epochs 24 --lam-concept 0.3 --seed "$S" --patch-relu --out "relu6_s$S"
  echo "  EXIT=$? relu6_s$S  $(date '+%H:%M:%S')"
done
date '+%F %H:%M:%S'; echo "=== ROUND 28 C1 COMPLETE ==="; touch "$ROOT/lens/runs/RELU6-DONE"
