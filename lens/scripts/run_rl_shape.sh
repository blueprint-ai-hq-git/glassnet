#!/bin/bash
# Reward shape, one change from rl_d01 (which reached 20.08% with echo 42.4%): correctness now pays 3.0 instead of 1.0,
# while the repetition charge stays at 0.1. Purpose: a side penalty should be a tie-breaker, never something the model
# can get rich by collecting (rl at lam 1.0 earned 0.40 per step by echoing and gave up 18 pp of accuracy for it).
# PREDICTION before the run: accuracy within 2 pp of the 24.17% control AND echo below 31.0%.
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
export OPENBLAS_NUM_THREADS=2
LOG=lens/runs/RL-SHAPE.txt
{
echo "=== $(date '+%F %T') ARM w3 (w_correct 3.0, lam_rep 0.1) ==="
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/scripts/train_rl.py --mode rl --w-correct 3.0 --lam-rep 0.1 \
  --steps 2000 --batch 256 --lr 0.05 --out rl_w3 --device gpu
echo "=== $(date '+%F %T') RL SHAPE DONE rc=$? ==="
} >> $LOG 2>&1
