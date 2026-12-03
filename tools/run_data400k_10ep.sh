#!/bin/bash
# TEN EPOCHS AT THE BIGGER BUDGET - where does ACCURACY peak?
# Measured on 356,940 windows, d256 (2,196,458 params), one seed, both arms:
#   our rule  ppl 229.9 172.0 148.0 141.6 145.4 150.4   acc 22.06 28.10 32.28 35.19 37.56 40.12 %
#   plain SGD ppl 259.4 197.7 171.6 168.7 159.8 163.6   acc 22.63 26.86 29.59 31.90 33.48 35.31 %
# Perplexity peaks at epoch 4 for ours and 5 for plain SGD, but assistant-token accuracy is still rising steeply at epoch 6 for both. The ceiling on the metric that
# actually matters to a user has therefore not been found. This arm continues the same two runs to ten epochs.
# BARS, written before any number exists:
#   ACCURACY PEAK FOUND   the epoch with the best assistant accuracy is named for each arm, and our rule's best exceeds its epoch-6 figure of 40.12% or the report
#                         states plainly that 40.12% was the ceiling at this budget.
#   ORDERING HOLDS        our rule's accuracy is above plain SGD's at every epoch, as perplexity was.
#   NO GAIN               our rule's best accuracy over ten epochs does not exceed 40.12% by at least 1 point. Then six epochs is the honest configuration for
#                         accuracy at this budget and the page says so with the numbers.
# One seed per arm, same as the runs it extends; no mean is claimed.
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
echo "=== 357k WINDOWS, 10 EPOCHS, BOTH ARMS ==="; date '+%F %H:%M:%S'
for ARM in standard ours; do
  TAG="data400k10_${ARM}_s0"
  echo "--- $TAG $(date '+%H:%M:%S')"
  if [ "$ARM" = "ours" ]; then OPT="--opt relgrad --opt-lr 0.4"; else OPT="--method standard --lr 0.4"; fi
  nice -n 19 ionice -c3 "$PY" -u "$TR" --d 256 --window 64 --epochs 10 --batch 32 --device gpu --assistant-only \
    --seed 0 --max-windows 400000 --out "$TAG" $OPT --gates off
  echo "  EXIT=$? $TAG"; nvidia-smi --query-gpu=memory.used --format=csv,noheader | tail -1
done
date '+%F %H:%M:%S'; echo "=== TEN-EPOCH BIG-BUDGET COMPLETE ==="; touch "$ROOT/lens/runs/DATA400K10-DONE"
