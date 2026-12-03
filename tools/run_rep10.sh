#!/bin/bash
# REPLICATION OF THE TEN-EPOCH RESULT - one seed is not a result.
# Measured, seed 0, 356,940 windows, d256 (2,196,458 params), both arms, ten epochs:
#   our rule  accuracy 22.06 28.10 32.28 35.19 37.56 40.12 41.95 43.52 45.22 46.78 %
#   plain SGD accuracy 22.63 26.86 29.59 31.91 33.35 34.97 35.81 36.80 37.28 37.72 %
#   held-out perplexity peaks at epoch 4 for ours (141.6) and epoch 5 for plain SGD (159.7)
# The gap at epoch 10 is +9.06 points in our favour. This launcher re-runs the same two arms at the seed named in $SEED so the gap can be checked by seed rather
# than taken from one draw.
# BARS, written before any number exists:
#   REPLICATES   the epoch-10 accuracy gap is in our favour at this seed AND at least +3.00 points. Then the direction and a conservative size of the effect
#                both reproduce, and the three seeds can be quoted as a mean with its spread.
#   WEAKENS      the gap is positive but below +3.00 points. Then the seed-0 figure was an optimistic draw and the honest figure is the per-seed list.
#   FAILS        the gap is zero or negative. Then the seed-0 advantage did not reproduce and the page says so with both seeds shown.
set -uo pipefail
SEED="${SEED:?SEED must be set by the launcher}"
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
echo "=== REPLICATION seed $SEED, 357k windows, 10 epochs, both arms ==="; date '+%F %H:%M:%S'
for ARM in standard ours; do
  TAG="rep10_${ARM}_s${SEED}"
  echo "--- $TAG $(date '+%H:%M:%S')"
  if [ "$ARM" = "ours" ]; then OPT="--opt relgrad --opt-lr 0.4"; else OPT="--method standard --lr 0.4"; fi
  nice -n 19 ionice -c3 "$PY" -u "$TR" --d 256 --window 64 --epochs 10 --batch 32 --device gpu --assistant-only \
    --seed "$SEED" --max-windows 400000 --out "$TAG" $OPT --gates off
  echo "  EXIT=$? $TAG"; nvidia-smi --query-gpu=memory.used --format=csv,noheader | tail -1
done
date '+%F %H:%M:%S'; echo "=== REPLICATION seed $SEED COMPLETE ==="; touch "$ROOT/lens/runs/REP10-s${SEED}-DONE"
