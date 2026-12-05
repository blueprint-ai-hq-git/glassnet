#!/bin/bash
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"   # resolved from this file, no machine path
# Keep-learning arms: mixed stream (50% corpus / 50% copy), copy path frozen only on LANGUAGE batches.
# Sequential so the GPU stays far under the 5 GB budget and the desktop keeps its share.
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
mkdir -p logs/keep
COMMON="--steps 4000 --batch 128 --corpus-frac 0.5 --ckpt-from lens/runs/chat/early_s0_ep1000.npz --eval-every 500 --device gpu"
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/scripts/train_copy_task.py $COMMON \
    --freeze-pointer --freeze-extra concept.W --freeze-scope corpus --out keep_scoped > logs/keep/keep_scoped.log 2>&1
echo "arm keep_scoped done rc=$?"
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/scripts/train_copy_task.py $COMMON \
    --freeze-pointer --freeze-extra concept.W --freeze-scope all --out keep_always > logs/keep/keep_always.log 2>&1
echo "arm keep_always done rc=$?"
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/scripts/train_copy_task.py $COMMON \
    --out keep_none > logs/keep/keep_none.log 2>&1
echo "arm keep_none done rc=$?"
echo "KEEP ARMS COMPLETE"
