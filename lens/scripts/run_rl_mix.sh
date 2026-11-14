#!/bin/bash
# Entropy-anchored RL arm. The 2026-11-11 diagnostic showed reward-only training collapses the distribution
# (entropy 4.28 -> 1.21, in-window mass 0.96 -> 1.55, correct-token mass 0.148 -> 0.223) while argmax accuracy stays
# flat. That collapse is why sampled accuracy fell to 12% and confidence error rose to 0.92: the model is not wrong,
# it is certain about almost nothing. One change against rl_w3: add a supervised term (ce_mix 0.5) as an anchor.
# PREDICTION: entropy stays above 3.5, echo below 31%, ECE at or below 0.30, accuracy at or above the control's.
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
export OPENBLAS_NUM_THREADS=2
LOG=lens/runs/RL-MIX.txt
{
echo "=== $(date '+%F %T') ARM mix (w_correct 3.0, lam_rep 0.1, ce_mix 0.5) ==="
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/scripts/train_rl.py --mode rl --w-correct 3.0 --lam-rep 0.1 \
  --ce-mix 0.5 --steps 2000 --batch 256 --lr 0.05 --out rl_mix --device gpu
echo "=== $(date '+%F %T') RL MIX DONE rc=$? ==="
} >> $LOG 2>&1
