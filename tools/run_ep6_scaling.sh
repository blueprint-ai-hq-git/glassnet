#!/bin/bash
# DOES THE STEP-SAVING HOLD WITH A LONGER BUDGET? Six epochs, both arms, three seeds.
#
# Measured so far at four epochs, three seeds, d256, window 64, batch 32, 120k windows, paired by seed:
#   our step rule at 0.4, gates off vs plain SGD at 0.4:
#     final train loss 4.142 +-0.005 vs 4.478 +-0.007     held-out ppl 297.01 vs 299.03     asst acc 24.47% vs 23.59%
#     steps to the same loss: ratio 1.474 / 1.467 early, 1.192 / 1.231 / 1.202 later = 16.0 to 32.6% fewer steps
#     three gates on top of the corrected step cost 2.2 nats at seed 0 (6.340 vs 4.141), so the gates are off in the shipped method.
#
# The open question this arm answers: does that 16-33% step saving hold, grow or shrink when the budget doubles? A four-epoch advantage can be a
# small-budget effect - early training is where a per-tensor fixed-norm step helps most, and a longer run gives the plain rule time to catch up.
#
# BARS, written before any number exists (four-epoch references above):
#   HOLDS   the steps-to-target ratio stays at or above 1.10 at the target losses that BOTH arms reach, on at least 2 of 3 seeds.
#   GROWS   the ratio at the deepest common target is at least 0.05 higher than at four epochs (1.202).
#   SHRINKS the ratio at the deepest common target falls below 1.05 - then the advantage is a small-budget effect and is described that way.
# FALSIFIER: if plain SGD closes the gap entirely (ratio at or below 1.00) at any common target, our rule is NOT faster on this task at this budget and
#           the corrected public claim has to say so with this arm as its source.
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

COMMON="--d 256 --window 64 --epochs 6 --batch 32 --device gpu --assistant-only --max-windows 120000"

echo "=== SIX-EPOCH SCALING: our step rule vs plain SGD ==="; date '+%Y-%m-%d %H:%M:%S'
for SEED in 0 1 2; do
  echo "--- ep6_std_s${SEED}  plain SGD 0.4  seed=$SEED  $(date '+%H:%M:%S')"
  nice -n 19 ionice -c3 "$PY" -u "$TR" $COMMON --seed "$SEED" --out "ep6_std_s${SEED}" --method standard --lr 0.4 --gates off
  echo "  EXIT=$?"
  echo "--- ep6_ours_s${SEED}  our step rule 0.4, gates off  seed=$SEED  $(date '+%H:%M:%S')"
  nice -n 19 ionice -c3 "$PY" -u "$TR" $COMMON --seed "$SEED" --out "ep6_ours_s${SEED}" --method standard --opt relgrad --opt-lr 0.4 --gates off
  echo "  EXIT=$?"
done
date '+%Y-%m-%d %H:%M:%S'
echo "=== SIX-EPOCH ARM COMPLETE: tools/learning_speed.py --a ours=lens/runs/chat/ep6_ours_s*_history.jsonl --b std=lens/runs/chat/ep6_std_s*_history.jsonl ==="
touch "$ROOT/lens/runs/EP6-DONE"
