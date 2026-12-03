#!/bin/bash
# WHERE DOES THE CURVE PEAK AT THE BIGGER BUDGET? Six epochs on 356,940 windows, both arms.
# Measured at this window budget, three epochs (d256, 2,196,458 parameters, gates off, seed 0):
#   our step rule   held-out ppl 229.9 / 172.0 / 148.0   accuracy 32.28%   train loss 4.105
#   plain SGD       held-out ppl 259.4 / 197.7 / 171.6   accuracy 29.59%   train loss 4.390
# The curve is still falling steeply at epoch 3, unlike the 120k-window runs which turned up after epoch 3, so the peak at this budget has not been found yet.
# This arm runs the same two arms for six epochs to find it.
# BARS, written before any number exists:
#   MORE EPOCHS PAY   both arms' held-out perplexity at epoch 6 is lower than at epoch 3, and our rule stays below plain SGD at every epoch measured.
#   TURN FOUND        the best epoch for either arm is before epoch 6, and the report names it as the peak at this budget with the epoch number.
#   NO GAIN           our rule's epoch-6 perplexity is not better than its epoch-3 figure by at least 5 points. Then the three-epoch configuration is the
#                     honest one at this budget and the page says so.
# One seed per arm, same as the three-epoch run it extends, so no mean is claimed.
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
echo "=== 357k WINDOWS, 6 EPOCHS, BOTH ARMS ==="; date '+%F %H:%M:%S'
for ARM in standard ours; do
  TAG="data400k6_${ARM}_s0"
  echo "--- $TAG $(date '+%H:%M:%S')"
  if [ "$ARM" = "ours" ]; then OPT="--opt relgrad --opt-lr 0.4"; else OPT="--method standard --lr 0.4"; fi
  nice -n 19 ionice -c3 "$PY" -u "$TR" --d 256 --window 64 --epochs 6 --batch 32 --device gpu --assistant-only \
    --seed 0 --max-windows 400000 --out "$TAG" $OPT --gates off
  echo "  EXIT=$? $TAG"; nvidia-smi --query-gpu=memory.used --format=csv,noheader | tail -1
done
date '+%F %H:%M:%S'; echo "=== 357k SIX-EPOCH COMPLETE ==="; touch "$ROOT/lens/runs/DATA400K6-DONE"
