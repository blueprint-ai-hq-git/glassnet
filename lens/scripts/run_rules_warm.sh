#!/bin/bash
# CONCEPT WARMUP: concept loss x5 for the first 800 steps, then 1x for the remaining 2200.
# Why: on the same 12 concepts, a constant 1x gave 16.65% accuracy / 71.8% honesty and a constant 5x gave 13.47% / 92.0%.
# If a concept that becomes honest early STAYS honest once the weight is released, this recovers most of the accuracy
# while holding the honesty gate. If honesty collapses back toward 70% when the weight drops, then honesty is not a state
# the model holds but a tax it pays every step, and the 3.18 point price is unavoidable.
# PREDICTION: honesty at or above 85%, accuracy at or above 15.5% (i.e. within 1.2 points of the 16.65% at constant 1x).
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
export OPENBLAS_NUM_THREADS=2
export CHAT_DATA_DIR="$PWD/data/chat/prepared_mix_ctrl_honest"
LOG=lens/runs/RULES-WARM.txt
{
echo "=== $(date '+%F %T') 12 honest concepts, concept loss 5x for 800 steps then 1x, 3000 steps total ==="
STEPS=3000 LR=0.03 POOL=both RICH=1 SEL=1 CONC_HI=5.0 CONC_LO=1.0 CONC_WARM=800 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/scripts/train_rules.py
echo "=== $(date '+%F %T') WARM DONE rc=$? ==="
} >> $LOG 2>&1
