#!/bin/bash
# THE CORRECTED A/B: OUR STEP RULE AT ITS OWN STEP SIZE, GATES OFF
#
# What is already measured, same config (d256, window 64, batch 32, 4 epochs, assistant-only, 120k windows), seed 0:
#   standard  plain SGD lr 0.4, gates off   train loss 6.245 / 5.443 / 4.953 / 4.475   held-out ppl 303.24
#   ours      as shipped (relgrad 0.0441256 + both gates)   7.135 / 6.577 / 6.447 / 6.371   ppl 657.98
#   step rule alone at 0.0441256, gates off                 6.846 / 6.159 / 5.906 / 5.715
#   gates alone on plain SGD                                6.661 / 6.252 / 6.156 / 6.077
#   our step rule at 0.4, gates off, epochs 1-2             5.991 / 5.191   (standard: 6.245 / 5.443)
#
# So the inherited step size 0.0441256 - calibrated at d512 and applied at d256 - was the dominant fault, and at 0.4 our own rule is ahead of plain SGD
# after each of the first two epochs. This arm measures that properly: three seeds, four epochs, our step rule at 0.4 with the gates OFF, against the
# standard arms already measured at the identical configuration and the same seeds.
#
# BARS, written before any number exists (paired by seed, standard final train loss 4.475 / 4.486 / 4.472 and held-out ppl 303.24 / 291.14 / 302.72):
#   PRIMARY    our rule's final training loss is BELOW the standard arm's at the same seed, in at least 3 of 3 seeds.
#   SECONDARY  the standard arm's final loss is reached in at most 3 of the 4 epochs (a 25% saving in steps), in at least 2 of 3 seeds.
#   TERTIARY   held-out perplexity is below the standard arm's at the same seed, in at least 2 of 3 seeds.
# FALSIFIER      our rule is worse than the standard arm in 2 or more of 3 seeds on any two of the three measures. Then the step-size repair did NOT make
#                our rule faster, and it is published as a negative with the sweep that motivated it.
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

echo "=== CORRECTED A/B: our step rule at 0.4, gates off, three seeds ==="; date '+%Y-%m-%d %H:%M:%S'
for SEED in 0 1 2; do
  TAG="relgrad04_s${SEED}"
  echo "--- $TAG  opt=relgrad opt_lr=0.4 gates=off seed=$SEED  $(date '+%H:%M:%S')"
  nice -n 19 ionice -c3 "$PY" -u "$TR" \
    --d 256 --window 64 --epochs 4 --batch 32 --device gpu --assistant-only \
    --seed "$SEED" --max-windows 120000 --out "$TAG" \
    --method standard --opt relgrad --opt-lr 0.4 --gates off
  echo "  EXIT=$? $TAG"
done
date '+%Y-%m-%d %H:%M:%S'
echo "=== CORRECTED A/B COMPLETE: compare lens/runs/chat/relgrad04_s*_history.jsonl against ab_standard_s*_history.jsonl ==="
touch "$ROOT/lens/runs/RELRGRAD04-DONE"
