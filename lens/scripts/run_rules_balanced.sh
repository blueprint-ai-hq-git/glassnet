#!/bin/bash
# Same three-layer model, same recipe, but concept honesty measured with BALANCED accuracy.
# Why: the median concept is true in only 16.3% of held-out windows, so always answering "no" scores 83.7% plain accuracy
# - higher than the 79.2% the model scored. The old number was inflated by class imbalance and the conclusion drawn from
# it ("concepts are 79% honest") was wrong. Balanced accuracy cannot be gamed by a dead neuron: it scores 50%.
# PREDICTION: balanced concept honesty lands between 50% and 75%, i.e. well below the 79.2% plain figure, while the
# token accuracy is unchanged at about 19.7%.
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
export OPENBLAS_NUM_THREADS=2
export CHAT_DATA_DIR="$PWD/data/chat/prepared_mix_ctrl_honest"
LOG=lens/runs/RULES-BALANCED.txt
{
echo "=== $(date '+%F %T') BOTH inputs, balanced concept metric, 3000 steps, lr 0.03 ==="
STEPS=3000 LR=0.03 POOL=both nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/scripts/train_rules.py
echo "=== $(date '+%F %T') BALANCED DONE rc=$? ==="
} >> $LOG 2>&1
