#!/bin/bash
# FIND OUR STEP RULE'S OWN BEST STEP SIZE
#
# The trainer prints, for our relative-gradient rule: "the update of every tensor has norm exactly 0.0441256 in weight space; --lr (0.4) is NOT the step
# size for this rule and is not used". Plain SGD at --lr 0.4 takes steps whose size follows the gradient, which at this width are much larger. So the
# measured slowdown of our method may be nothing more than a step size calibrated at a DIFFERENT width (the recorded calibration run used d512; the A/B
# used d256).
#
# The owner's own instruction is the reason this matters: build OUR training method FIRST and then find ITS best settings - settings measured on the old
# loop do not transfer. This arm does exactly that for the one knob the rule exposes.
#
# One epoch per arm, gates OFF so only the step rule is measured, seed 0, everything else identical to the A/B and the isolation run:
#   relgrad opt_lr 0.0441256   (the recorded calibration, the value the A/B used)
#   relgrad opt_lr 0.1000
#   relgrad opt_lr 0.2000
#   relgrad opt_lr 0.4000
# Reference points measured in the same config, same seed: plain SGD at lr 0.4 reaches train loss 6.245 after epoch one, and our method at 0.0441256
# reaches 7.135 after epoch one and 6.371 after four.
#
# BARS, written before any number exists:
#   - the method's own step is the smallest value whose epoch-1 training loss is at or below plain SGD's epoch-1 loss (6.245) without divergence.
#   - divergence is defined as a training loss that rises between epoch 1 of that arm and any later epoch, or a non-finite value.
#   - if NO value in this grid reaches 6.245, the step rule cannot match plain SGD on this task at this width at any step size tried, and the honest
#     statement is that our rule's step size is not the explanation - the rule itself is slower here.
# FALSIFIER: two or more values diverging means the grid is above the rule's stability edge and must walk downward instead; the arm then reports the
# stability edge rather than pretending the sweep was clean.
set -uo pipefail
ROOT="${GLASSNET_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}" || exit 1
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
export PYTHONPATH="$ROOT:$ROOT/lens/scripts:$ROOT/lens/runs/_tmp"
export CHAT_DATA_DIR="$ROOT/data/chat/prepared_bpe"
export TC_CONCEPTS="chat_concepts_wide"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2

PY="$ROOT/.venv-gpu/bin/python3"
[ -x "$PY" ] || PY="$(command -v python3)"
"$PY" -c "import numpy" 2>/dev/null || { echo "REFUSING: $PY cannot import numpy" >&2; exit 2; }
TR="${GLASSNET_TRAINER:-$ROOT/tools/train_chat_prefix3.py}"
[ -f "$TR" ] || { echo "REFUSING: trainer not found at $TR" >&2; exit 2; }

COMMON="--d 256 --window 64 --epochs 2 --batch 32 --device gpu --assistant-only --seed 0 --max-windows 120000 --gates off --method standard --opt relgrad"

echo "=== OUR STEP RULE'S OWN STEP SIZE ==="; date '+%Y-%m-%d %H:%M:%S'
for LR in 0.0441256 0.1 0.2 0.4; do
  TAG="step_${LR}"
  echo "--- $TAG  opt_lr=$LR  $(date '+%H:%M:%S')"
  nice -n 19 ionice -c3 "$PY" -u "$TR" $COMMON --opt-lr "$LR" --out "$TAG"
  echo "  EXIT=$? $TAG"
done
date '+%Y-%m-%d %H:%M:%S'
echo "=== SWEEP COMPLETE: lens/runs/chat/step_*_history.jsonl against ab_standard_s0_history.jsonl ==="
touch "$ROOT/lens/runs/STEP-SWEEP-DONE"
