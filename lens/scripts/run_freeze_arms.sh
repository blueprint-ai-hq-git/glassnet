#!/bin/bash
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"   # resolved from this file, no machine path
# Three arms, run SEQUENTIALLY so the GPU stays well under the 5 GB budget and the desktop keeps its share.
# All continue from the best copy checkpoint (ep1000, held-out 71.0%) with LANGUAGE-ONLY batches.
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
mkdir -p logs/freeze lens/runs/chat
PY=nice\ -n\ 19\ ionice\ -c\ 3\ .venv-gpu/bin/python3
COMMON="--steps 4000 --batch 128 --corpus-frac 1.0 --ckpt-from lens/runs/chat/early_s0_ep1000.npz --eval-every 500 --device gpu"
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/scripts/train_copy_task.py $COMMON \
    --freeze-pointer --freeze-extra concept.W --out freeze_copy > logs/freeze/freeze_copy.log 2>&1
echo "arm freeze_copy done rc=$?"
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/scripts/train_copy_task.py $COMMON \
    --freeze-extra answer.W,dmix --out freeze_control > logs/freeze/freeze_control.log 2>&1
echo "arm freeze_control done rc=$?"
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/scripts/train_copy_task.py $COMMON \
    --out freeze_none > logs/freeze/freeze_none.log 2>&1
echo "arm freeze_none done rc=$?"
echo "FREEZE ARMS COMPLETE"
