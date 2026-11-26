#!/bin/bash
# REPLICATION of rung C (8M windows, 120,000 steps). Rung C bought +1.65 accuracy points over the starting model, the largest
# accuracy gain measured today, but it is ONE SEED. Today has already shown a sub-0.2-point difference is not distinguishable
# without seeds, so this repeats the exact configuration on a different sampling seed.
# PREDICTION, before running: seed 2 lands within 0.5 points of seed 1's 14.97%, confirming a gain of at least 1.2 points over
# the 13.33% baseline. FALSIFIER: if seed 2 comes in below 14.0%, the 1.65-point gain does not replicate and gets withdrawn.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
OLD_ARMS=plain OLD_TAG=_poolC_s2 OLD_POOL=256000000 OLD_TRAINW=8000000 OLD_STEPS=120000 OLD_SEEDS=2 \
  nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u exp_old_model_replay.py
echo "RUNG C SEED2 EXIT=$?"
