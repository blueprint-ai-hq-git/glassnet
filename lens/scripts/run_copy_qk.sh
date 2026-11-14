#!/bin/bash
# Learned query/key pointer + a training set big enough that memorising it is not a shortcut.
#
# Evidence: the fixed-query pointer at 15,000 steps reached loss 0.0055 (it memorised its 4,000 windows exactly) with
# taught 20.5% and held-out 0.2%. Loss near zero plus held-out near zero is memorisation, not an operation.
# TWO changes here, and they are not independent: bigger data alone would still leave the model unable to say WHAT to
# look for, and learned Q/K alone would still be able to memorise 4,000 windows. Recorded as a pair for that reason.
# PREDICTION: taught >60% and held-out >30% within 6,000 steps on 200,000 distinct windows.
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
export OPENBLAS_NUM_THREADS=2
LOG=lens/runs/COPY-QK.txt
{
echo "=== $(date '+%F %T') pointer + learned Q/K + 200k windows, 6000 steps, lr 0.3, GPU ==="
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/scripts/train_copy_task.py \
  --pointer --pointer-qk --train-items 200000 --steps 6000 --batch 256 --lr 0.3 --eval-every 1000 \
  --out copy_qk_s0 --device gpu
echo "=== $(date '+%F %T') COPY QK DONE rc=$? ==="
} >> $LOG 2>&1
