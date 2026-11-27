#!/bin/bash
# REPLICATION of today's best readable number, because a single seed is not a result (project replication rule).
# Measured once: the fully readable model (no direct route, 21 maths concepts) scored MATH-500 16/500 = 3.2% at epoch 10, in-domain
# 1.7%, with 6 of 21 concepts honestly labelled. That is one seed. This runs seeds 1 and 2 with the identical invocation.
# PREDICTION: MATH-500 lands in 2.0-4.4% for both seeds (16 +- 6 items of 500), i.e. the 3.2% replicates as a small real effect.
# FALSIFIER: a seed below 1.0% (under 5 of 500) means the 3.2% was noise and the readable model has no measured maths ability.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
export PYTHONPATH="/run/media/yahya/HARD DISK 4/GlassNet:/run/media/yahya/HARD DISK 4/GlassNet/lens/scripts:/run/media/yahya/HARD DISK 4/GlassNet/lens/runs/_tmp"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export CHAT_DATA_DIR="/run/media/yahya/HARD DISK 4/GlassNet/data/math/prepared_v2"
export TC_CONCEPTS="chat_concepts_maths"
for SEED in 1 2; do
  echo "=== READABLE seed $SEED: no direct route, 10 epochs ==="; date '+%H:%M:%S'
  nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/runs/_tmp/train_chat_prefix3.py \
    --d 512 --window 32 --epochs 10 --lr-decay 0.7 --batch 128 --device gpu \
    --assistant-only --seed $SEED --out math_readable_s$SEED --max-windows 900000
  echo "TRAIN EXIT=$?"
  EVAL_W=32 EVAL_MAXNEW=120 EVAL_BATCH=50 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/eval_math500.py lens/runs/chat/math_readable_s${SEED}_ep10.npz data/math/prepared_v2
  echo "EVAL EXIT=$?"
done
date '+%H:%M:%S'; echo "READABLE-SEEDS COMPLETE"
