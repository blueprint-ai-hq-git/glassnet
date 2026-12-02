#!/bin/bash
# MORE DATA, NOT MORE WIDTH - does the overfitting after epoch 3 come from the window budget?
# Today's curves say both arms peak at epoch 3 and then degrade, on 120,000 windows. If that degradation is the budget being memorised, then 3.3x more data at the
# SAME number of epochs should raise the peak and delay the turn. That is the owner's actual goal written as a measurement: learn from data, do not memorise it.
#
# One change against the measured d256 / 120k-window runs: --max-windows 400000. Epochs stay at 3, width stays at d256, both arms, one seed each first because this is
# a coarse direction test and each run is about an hour.
#
# BARS, written before any number exists (120k-window references, best held-out ppl: ours 275.0 and 271.7, plain SGD 291.5 and 286.4; steps ratio 1.19-1.23):
#   MORE DATA HELPS  our rule's held-out perplexity at 400k windows beats its own 120k figure by at least 10 points, and plain SGD's improves too.
#   ORDERING HOLDS   our rule still beats plain SGD at the same window budget.
#   BUDGET IS NOT THE CAUSE  neither arm improves by 5 points. Then the degradation after epoch 3 is not simply a small data budget and the next suspect is the
#                    model's capacity to fit this corpus, with the memorisation measurement as the follow-up.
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
echo "=== 400k WINDOWS, 3 EPOCHS, BOTH ARMS ==="; date '+%F %H:%M:%S'
for ARM in standard ours; do
  TAG="data400k_${ARM}_s0"
  echo "--- $TAG $(date '+%H:%M:%S')"
  if [ "$ARM" = "ours" ]; then OPT="--opt relgrad --opt-lr 0.4"; else OPT="--method standard --lr 0.4"; fi
  nice -n 19 ionice -c3 "$PY" -u "$TR" --d 256 --window 64 --epochs 3 --batch 32 --device gpu --assistant-only \
    --seed 0 --max-windows 400000 --out "$TAG" $OPT --gates off
  echo "  EXIT=$? $TAG"; nvidia-smi --query-gpu=memory.used --format=csv,noheader | tail -1
done
date '+%F %H:%M:%S'; echo "=== 400k COMPLETE ==="; touch "$ROOT/lens/runs/DATA400K-DONE"
