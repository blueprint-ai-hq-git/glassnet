#!/bin/bash
# THE ROOT CAUSE, ACTED ON. Three measurements this wake: (1) reference chains draw 76.5% of their operand slots from the question or
# an earlier step, so the task is mostly COPYING numbers; (2) repairing the model's arithmetic on its own operands scored 0/40, so the
# operands are wrong and arithmetic was never the binding constraint; (3) lens/model.py records that THIS ARCHITECTURE CANNOT COPY -
# "17.5% on taught words, 0.0% on held-out at every checkpoint" (docs/history/COPY-TASK-STRUCTURAL.md) - and a pointer mechanism exists
# but is OFF BY DEFAULT, which is why every chain checkpoint I trained has only emb / concept / answer tensors and no pointer.
#
# ONE ARCHITECTURE COMPONENT CHANGED - the pointer is switched on. Same data, same recipe, same seed.
# PREDICTION: questions with at least one calculator-VERIFIED step rise from 20.00% to >= 50.00%.
# FALSIFIER: under 25.00% means copying was not the blocker either, and the ceiling is elsewhere.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)" || exit 1
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
export PYTHONPATH="$ROOT:$ROOT/lens/scripts:$ROOT/lens/runs/_tmp"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export CHAT_DATA_DIR="$ROOT/data/math/prepared_chains"
export TC_CONCEPTS="chat_concepts_maths"
echo "=== TRAIN with the POINTER ENABLED (--attention) ==="; date '+%H:%M:%S'
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/runs/_tmp/train_chat_prefix3.py \
  --d 512 --window 32 --epochs 10 --lr-decay 0.7 --batch 128 --device gpu --attention \
  --assistant-only --seed 0 --out math_chains_attn --max-windows 900000
echo "TRAIN EXIT=$?"; date '+%H:%M:%S'
echo "=== tensors in the new checkpoint (the pointer must be there) ==="
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -c "import numpy as np; z=np.load('$ROOT/lens/runs/chat/math_chains_attn_ep10.npz'); print(z.files)"
touch lens/runs/TRAIN-CHAINS-ATTN-DONE
