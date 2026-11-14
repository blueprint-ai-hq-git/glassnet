#!/bin/bash
# ORDER-PRESERVING rule layer, correctly wired this time.
# The earlier "ordered" run was a duplicate of the mean-pool run: my patch applied POOL=last to the ablation function
# only, so forward() still mean-pooled. The tell was two runs printing identical losses to four decimals.
# PREDICTION: held-out accuracy beats the printed trivial baseline (5.42%) by at least 1 point.
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
export OPENBLAS_NUM_THREADS=2
export CHAT_DATA_DIR="$PWD/data/chat/prepared_mix_ctrl_honest"
LOG=lens/runs/RULES-ORD2.txt
{
echo "=== $(date '+%F %T') ORDER PRESERVED (last-token pool), 3000 steps, lr 0.03 ==="
STEPS=3000 LR=0.03 POOL=last nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/scripts/train_rules.py
echo "=== $(date '+%F %T') ORD2 DONE rc=$? ==="
} >> $LOG 2>&1
