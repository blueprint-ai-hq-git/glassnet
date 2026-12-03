#!/bin/bash
# WIDTH REPLICATION - does our 16% step saving survive a bigger model?
# Everything measured so far is d256 (2.2M parameters). The owner's goal is a small model that beats a regular one, so the advantage has to hold when the model
# gets wider, otherwise it is a small-model curiosity. One change against the measured d256 runs: d 512. Epochs cut to 3 to keep the batch inside a sane wall clock;
# the step-saving comparison is within-budget and paired, so a shorter budget is legitimate as long as BOTH arms get it.
# BARS, written before any number exists:
#   HOLDS  at the target losses both arms reach, steps-to-target ratio (plain SGD / ours) is at least 1.10, agreeing on 2 of 2 seeds.
#   FAILS  the ratio falls below 1.05, or the sign disagrees between the two seeds. Then the advantage is a small-width effect and the page says so.
set -uo pipefail
ROOT="${GLASSNET_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
[ -d "$ROOT/lens" ] || { echo "REFUSING: set GLASSNET_ROOT to the project tree" >&2; exit 2; }
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
export PYTHONPATH="$ROOT:$ROOT/lens/scripts:$ROOT/lens/runs/_tmp"
export CHAT_DATA_DIR="$ROOT/data/chat/prepared_bpe" TC_CONCEPTS="chat_concepts_wide"
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3
PY="$ROOT/.venv-gpu/bin/python3"; "$PY" -c "import numpy" 2>/dev/null || exit 2
TR="$ROOT/lens/runs/_tmp/train_chat_prefix3.py"
echo "=== WIDTH REPLICATION d512 ==="; date '+%F %H:%M:%S'
for SEED in 0 1; do
  for ARM in standard ours; do
    TAG="w512_${ARM}_s${SEED}"
    echo "--- $TAG $(date '+%H:%M:%S')"
    if [ "$ARM" = "ours" ]; then OPT="--opt relgrad --opt-lr 0.4"; else OPT="--method standard --lr 0.4"; fi
    nice -n 19 ionice -c3 "$PY" -u "$TR" --d 512 --window 64 --epochs 3 --batch 32 --device gpu --assistant-only       --seed "$SEED" --max-windows 120000 --out "$TAG" $OPT --gates off
    echo "  EXIT=$? $TAG"
  done
done
date '+%F %H:%M:%S'; echo "=== WIDTH REPLICATION COMPLETE ==="; touch "$ROOT/lens/runs/W512B-DONE"
