#!/bin/bash
# TEN EPOCHS - does the held-out reversal keep growing?
# Six epochs showed our rule ahead on train loss and accuracy but behind on held-out perplexity (431.7 against 358.3), having been ahead at four epochs (297.01
# against 299.03). If that reverses once it may be noise; if the penalty grows with budget it is structural at this size and the next work is regularisation,
# not more steps. Same configuration as the six-epoch arm, one change: 10 epochs. Two seeds.
# BARS, written before any number exists (six-epoch figures: ours 3.318 train / 431.7 ppl / 27.15% acc, standard 3.682 / 358.3 / 25.61%):
#   BOUNDED   our held-out perplexity at ten epochs is within 5% of the standard arm's, and our training loss stays at least 0.3 lower. Then the penalty is a
#             constant, not a compounding, cost.
#   STRUCTURAL our held-out perplexity is more than 15% worse than the standard arm's. Then the faster in-sample learning is buying memorisation at this size
#             and the next arm is regularisation, with this run as its baseline.
#   MIDDLE    between 5% and 15%: reported as growing but not yet structural, with both epochs' figures side by side.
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
echo "=== TEN EPOCHS ==="; date '+%F %H:%M:%S'
for SEED in 0 1; do
  for ARM in standard ours; do
    TAG="ep10_${ARM}_s${SEED}"
    echo "--- $TAG $(date '+%H:%M:%S')"
    if [ "$ARM" = "ours" ]; then OPT="--opt relgrad --opt-lr 0.4"; else OPT="--method standard --lr 0.4"; fi
    nice -n 19 ionice -c3 "$PY" -u "$TR" --d 256 --window 64 --epochs 10 --batch 32 --device gpu --assistant-only       --seed "$SEED" --max-windows 120000 --out "$TAG" $OPT --gates off
    echo "  EXIT=$? $TAG"
  done
done
date '+%F %H:%M:%S'; echo "=== TEN EPOCHS COMPLETE ==="; touch "$ROOT/lens/runs/EP10-DONE"
