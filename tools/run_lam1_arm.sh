#!/bin/bash
# THE SHIPPED SUPERVISION WEIGHT, AT TODAY'S BUDGET - is 46.78% comparable to the 24.58% on the front page? Almost certainly not, and this arm finds out.
# The front-page figure was produced at 4M windows, 12 epochs, 53 concepts and concept weight lam 1.0 (docs/SHIPPED-VERIFY.md). Today's runs are 357k windows,
# 26 concepts and the trainer default lam 0.3. A heavier concept weight trades accuracy for concept reliability, so comparing 46.78% to 24.58% would be
# comparing two different supervision settings and calling it progress. This arm repeats today's ten-epoch comparison with lam 1.0 so the only difference from
# the front-page configuration is the data budget and epoch count, both of which are named.
# BARS, written before any number exists (today at lam 0.3: our rule 46.78%, plain SGD 37.72%, gap +9.06):
#   ORDERING HOLDS  our rule's accuracy exceeds plain SGD's at lam 1.0 at this budget. The size of the gap is reported as measured, not assumed to match 9.06.
#   THE PAGE NUMBER IS EXPLAINED  if our rule at lam 1.0 lands closer to the 24.58% front-page figure than to today's 46.78%, then the front-page number is a
#                    supervision-weight artefact and the page gets that sentence, with both figures and their configurations named.
#   THE PAGE NUMBER IS NOT EXPLAINED  if lam 1.0 stays above 35%, the concept weight does not account for the difference and the page's figure has some other
#                    cause that must be found before anything is claimed about progress.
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
echo "=== lam 1.0 AT TODAY'S BUDGET, lean-injection OFF (the shipped supervision) ==="; date '+%F %H:%M:%S'
for ARM in standard ours; do
  TAG="lam1_${ARM}_s0"
  echo "--- $TAG $(date '+%H:%M:%S')"
  if [ "$ARM" = "ours" ]; then OPT="--opt relgrad --opt-lr 0.4"; else OPT="--method standard --lr 0.4"; fi
  nice -n 19 ionice -c3 "$PY" -u "$TR" --d 256 --window 64 --epochs 10 --batch 32 --device gpu --assistant-only \
    --lam-concept 1.0 --seed 0 --max-windows 400000 --out "$TAG" $OPT --gates off
  echo "  EXIT=$? $TAG"; nvidia-smi --query-gpu=memory.used --format=csv,noheader | tail -1
done
date '+%F %H:%M:%S'; echo "=== lam 1.0 ARM COMPLETE ==="; touch "$ROOT/lens/runs/LAM1-DONE"
