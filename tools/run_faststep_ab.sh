#!/bin/bash
# THE FAST-STEP A/B: does the device-native rule cost what the host one does, and is it the same rule?
# MEASURED 2026-12-02 on 60 tensors of 512x512 (tools/check_opt_device_parity.py):
#   the SAME step to 4.470e-07 absolute / 1.918e-06 relative over 30 steps, and the step costs 8.38 ms on the GPU
#   against 157.19 ms for the host path - 18.77x. That test times the OPTIMISER STEP alone, on synthetic tensors, so it
#   says nothing about a real epoch; this arm measures a real epoch, same data, same seed, same rule, one flag apart.
# BARS, written before any number exists (host arm = --opt relgrad, fast arm = same plus --opt-device-native):
#   SAME RULE   at every epoch the fast arm's train loss is within 1% of the host arm's and its held-out accuracy within
#               0.50 points. Then the flag changes the speed and not the learning.
#   FASTER      the fast arm's wall clock per epoch is at least 2.00x lower than the host arm's, else the transfer cost was
#               not where the time went and the 18.77x microbenchmark was measuring the wrong thing.
#   If SAME RULE fails, the flag is NOT adopted no matter how fast it is, and the divergence is reported with its size.
set -uo pipefail
ROOT="${GLASSNET_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}" || exit 1
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
export PYTHONPATH="$ROOT:$ROOT/lens/scripts:$ROOT/lens/runs/_tmp"
export CHAT_DATA_DIR="$ROOT/data/chat/prepared_bpe" TC_CONCEPTS="chat_concepts_wide"
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3
PY="$ROOT/.venv-gpu/bin/python3"
[ -x "$PY" ] || PY="$(command -v python3)"
"$PY" -c "import numpy" 2>/dev/null || { echo "REFUSING: no numpy in interpreter" >&2; exit 2; }
TR="${GLASSNET_TRAINER:-$ROOT/tools/train_chat_prefix3.py}"
[ -f "$TR" ] || { echo "REFUSING: trainer missing" >&2; exit 2; }
"$PY" -m py_compile "$TR" || { echo "REFUSING: compile gate failed" >&2; exit 2; }
# WAIT for the wall-clock arm to finish: it measures seconds, so nothing may contend with it.
echo "waiting for lens/runs/TMATCH-DONE so the wall-clock arm is not disturbed..."; date '+%F %H:%M:%S'
for i in $(seq 1 720); do [ -f "$ROOT/lens/runs/TMATCH-DONE" ] && break; sleep 30; done
[ -f "$ROOT/lens/runs/TMATCH-DONE" ] || { echo "REFUSING: the wall-clock arm never reported done, not starting a run that would distort it" >&2; exit 3; }
echo "clear: $(date '+%F %H:%M:%S')"; sleep 30
echo "=== FAST-STEP A/B: host path vs device-native, 3 epochs each ==="
for ARM in host fast; do
  TAG="faststep_${ARM}_s0"
  EXTRA=""; [ "$ARM" = "fast" ] && EXTRA="--opt-device-native"
  echo "--- $TAG $(date '+%H:%M:%S')"
  nice -n 19 ionice -c3 "$PY" -u "$TR" --d 256 --window 64 --epochs 3 --batch 32 --device gpu --assistant-only \
    --seed 0 --max-windows 400000 --out "$TAG" --opt relgrad --opt-lr 0.4 $EXTRA --gates off
  echo "  EXIT=$? $TAG $(date '+%H:%M:%S')"
done
date '+%F %H:%M:%S'; echo "=== FAST-STEP A/B COMPLETE ==="; touch "$ROOT/lens/runs/FASTSTEP-DONE"
