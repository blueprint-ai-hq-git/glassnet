#!/bin/bash
# RUNG C: does the data lever keep paying? 8,000,000 windows, 120,000 steps (~0.24 epochs, same ratio as A and B).
# PREDICTION, written before running: rung C lands between 0.2 and 0.4 nats better than rung B (6.1032), i.e. the gain from
# 10x more data SHRINKS from 0.63 to roughly 0.3. FALSIFIER: if C is within 0.1 nats of B, the lever has flattened on this
# model and further tokens are wasted. If C is better by more than 0.6, the lever is not flattening at all and the next rung
# should be 10x again.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
echo "=== ARM C: 8,000,000 windows, 120,000 steps (~0.24 epochs), seed 1 ==="
OLD_ARMS=plain OLD_TAG=_poolC OLD_POOL=256000000 OLD_TRAINW=8000000 OLD_STEPS=120000 OLD_SEEDS=1 \
  nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u exp_old_model_replay.py
echo "ARM C EXIT=$?"
