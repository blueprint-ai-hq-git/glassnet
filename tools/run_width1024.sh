#!/bin/bash
# d1024 - DOES THE ADVANTAGE GROW WITH WIDTH? (third point on the width curve)
# Measured, three epochs, paired by seed, gates off:
#   d256 (2.2M params):  ours best held-out ppl 275.0 / 271.7   plain SGD 291.5 / 286.4   steps ratio 1.19-1.23
#   d512 (8.6M params):  ours 265.5 / 268.8                      plain SGD 286.2 / 282.0   steps ratio 1.184 / 1.216
# Both arms peak at epoch 3 in every run, so three epochs is the honest comparison budget and this arm keeps it fixed while doubling width again.
#
# BARS, written before any number exists:
#   HOLDS   steps-to-target ratio at least 1.10 on both seeds, and our rule's best held-out perplexity below plain SGD's on both seeds.
#   GROWS   the ratio at d1024 exceeds the d512 figure (1.184 / 1.216) by at least 0.03 on both seeds.
#   FAILS   the ratio drops below 1.10, or plain SGD beats our held-out perplexity on either seed. Then the advantage narrows as models grow and the page says so
#           with all three widths side by side.
#
# VRAM: d512 peaked around 1 GB; d1024 is expected near 2-3 GB, still inside the 5 GB rule. If it exceeded that the launch would be refused, not silently run.
set -uo pipefail
ROOT="${GLASSNET_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}" || exit 1
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
export PYTHONPATH="$ROOT:$ROOT/lens/scripts:$ROOT/lens/runs/_tmp"
export CHAT_DATA_DIR="$ROOT/data/chat/prepared_bpe" TC_CONCEPTS="chat_concepts_wide"
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3
PY="$ROOT/.venv-gpu/bin/python3"
[ -x "$PY" ] || PY="$(command -v python3)"
"$PY" -c "import numpy" 2>/dev/null || { echo "REFUSING: interpreter has no numpy" >&2; exit 2; }
TR="${GLASSNET_TRAINER:-$ROOT/tools/train_chat_prefix3.py}"
[ -f "$TR" ] || { echo "REFUSING: trainer missing" >&2; exit 2; }
echo "=== d1024 WIDTH POINT ==="; date '+%F %H:%M:%S'
for SEED in 0 1; do
  for ARM in standard ours; do
    TAG="w1024_${ARM}_s${SEED}"
    echo "--- $TAG $(date '+%H:%M:%S')"
    if [ "$ARM" = "ours" ]; then OPT="--opt relgrad --opt-lr 0.4"; else OPT="--method standard --lr 0.4"; fi
    nice -n 19 ionice -c3 "$PY" -u "$TR" --d 1024 --window 64 --epochs 3 --batch 32 --device gpu --assistant-only \
      --seed "$SEED" --max-windows 120000 --out "$TAG" $OPT --gates off
    echo "  EXIT=$? $TAG"
    nvidia-smi --query-gpu=memory.used --format=csv,noheader | tail -1
  done
done
date '+%F %H:%M:%S'; echo "=== d1024 COMPLETE ==="; touch "$ROOT/lens/runs/W1024-DONE"
