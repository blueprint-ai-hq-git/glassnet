#!/bin/bash
# Concept loss x2.5 - the dose between the two measured points. At x1 honesty was 64.9% with accuracy 19.68%; at x5
# honesty was 84.0% with accuracy 17.82%. The dial is monotone, so the useful question is where the accuracy loss is
# cheapest per point of honesty.
# PREDICTION: balanced honesty 75-80% with token accuracy within 1 point of 19.68%.
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
export OPENBLAS_NUM_THREADS=2
export CHAT_DATA_DIR="$PWD/data/chat/prepared_mix_ctrl_honest"
LOG=lens/runs/RULES-CONC25.txt
{
echo "=== $(date '+%F %T') concept loss x2.5, both inputs, 3000 steps, lr 0.03 ==="
STEPS=3000 LR=0.03 POOL=both CONC_W=2.5 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/scripts/train_rules.py
echo "=== $(date '+%F %T') CONC25 DONE rc=$? ==="
} >> $LOG 2>&1
