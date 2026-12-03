#!/bin/bash
# THE TIME-MATCHED TEST: does our rule still win when the opponent gets the SAME WALL CLOCK instead of the same epoch count?
# Measured today from the trainer's own wall-clock line and the history files:
#   plain SGD   48 s/epoch at 356,940 windows, d256, 2,196,458 params   ->  10 epochs =   480 s
#   our rule   275 s/epoch, 263 s/epoch after warmup                    ->  10 epochs = 2,750 s
# Our rule reaches the same training loss in 16 to 32.6 percent fewer OPTIMISATION STEPS, but each step costs about 5.5 times the wall clock, because the rule
# needs an extra probe pass per step. So every "learns faster" claim in this project so far is a claim about steps, not about seconds, and that distinction was
# never measured. This arm gives plain SGD 55 epochs (55 x 48 s = 2,640 s) against our rule's 10 epochs (2,750 s) - the same clock to within 4 percent.
# BARS, written before any number exists:
#   OUR RULE IS BETTER PER SECOND   plain SGD at 55 epochs, same clock, stays BELOW our rule's 46.76 percent epoch-10 accuracy at all three seeds.
#   OUR RULE ONLY SAVES STEPS       plain SGD at 55 epochs reaches or passes 46.76 percent. Then our rule buys faster convergence in steps and nothing in
#                                   wall clock, the probe overhead is the reason, and the next work is cutting that overhead rather than tuning the rule.
#   (Either way the comparison quotes seconds per epoch for both arms, from the trainer's own line, not from memory.)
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
echo "=== TIME MATCHED: plain SGD 55 epochs vs our rule 10 epochs, same clock ==="; date '+%F %H:%M:%S'
for SEED in 0 1 2; do
  TAG="tmatch_standard_s${SEED}"
  echo "--- $TAG $(date '+%H:%M:%S')"
  nice -n 19 ionice -c3 "$PY" -u "$TR" --d 256 --window 64 --epochs 55 --batch 32 --device gpu --assistant-only \
    --seed "$SEED" --max-windows 400000 --out "$TAG" --method standard --lr 0.4 --gates off
  echo "  EXIT=$? $TAG  $(date '+%H:%M:%S')"
done
date '+%F %H:%M:%S'; echo "=== TIME MATCHED COMPLETE ==="; touch "$ROOT/lens/runs/TMATCH-DONE"
