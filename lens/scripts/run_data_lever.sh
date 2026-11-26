#!/bin/bash
# DOES DISTINCT DATA STILL PAY ON THE REAL MODEL? Equal EPOCHS, not equal steps: the small-pool arm gets
# few steps and the big-pool arm gets steps in proportion to its size. Prediction written before running:
# the 2M-window arm beats the 200k-window arm by at least 0.3 nats, because every prior data test in this
# project found the same lever and it has never once been beaten by a mechanism.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 CUPY_ACCELERATORS=cub

echo "=== ARM A: 200,000 windows, 3,000 steps (~0.24 epochs), 2 seeds ==="
OLD_ARMS=plain OLD_TAG=_poolA OLD_POOL=16000000 OLD_TRAINW=200000 OLD_STEPS=3000 OLD_SEEDS=1,2 \
  nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u exp_old_model_replay.py
echo "ARM A EXIT=$?"

echo "=== ARM B: 2,000,000 windows, 30,000 steps (~0.24 epochs), 2 seeds ==="
OLD_ARMS=plain OLD_TAG=_poolB OLD_POOL=80000000 OLD_TRAINW=2000000 OLD_STEPS=30000 OLD_SEEDS=1,2 \
  nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u exp_old_model_replay.py
echo "ARM B EXIT=$?"
