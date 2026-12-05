#!/bin/bash
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"   # resolved from this file, no machine path
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
mkdir -p logs/keep
for S in 1 2; do
  COMMON="--steps 4000 --batch 128 --corpus-frac 0.5 --ckpt-from lens/runs/chat/early_s0_ep1000.npz --eval-every 500 --device gpu --seed $S"
  nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/scripts/train_copy_task.py $COMMON \
      --freeze-pointer --freeze-extra concept.W --freeze-scope corpus --out keep_scoped_s$S > logs/keep/keep_scoped_s$S.log 2>&1
  nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/scripts/train_copy_task.py $COMMON \
      --out keep_none_s$S > logs/keep/keep_none_s$S.log 2>&1
  echo "seed $S done"
done
echo "KEEP SEEDS COMPLETE"
