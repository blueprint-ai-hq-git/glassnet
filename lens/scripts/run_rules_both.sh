#!/bin/bash
# BOTH inputs: window mean (so the concept names "this window contains X" stay honest) AND the last token (so the rule
# layer has word order). Measured trade so far: mean pool -> concept honesty 86.5%, accuracy 9.20%; last-token pool ->
# accuracy 15.38%, honesty 70.7%. Neither gives both.
# PREDICTION: accuracy at or above 15% AND concept honesty at or above 85% in the same run.
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
export OPENBLAS_NUM_THREADS=2
export CHAT_DATA_DIR="$PWD/data/chat/prepared_mix_ctrl_honest"
LOG=lens/runs/RULES-BOTH.txt
{
echo "=== $(date '+%F %T') BOTH inputs (mean + last token), 3000 steps, lr 0.03 ==="
STEPS=3000 LR=0.03 POOL=both nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/scripts/train_rules.py
echo "=== $(date '+%F %T') BOTH DONE rc=$? ==="
} >> $LOG 2>&1
