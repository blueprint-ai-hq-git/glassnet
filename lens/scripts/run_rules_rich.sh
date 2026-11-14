#!/bin/bash
# RICH CONCEPTS: half the 36 concepts become positional/structural ("last token is a question mark", "window has 3+
# punctuation tokens") instead of all token-presence. Evidence: the bag-of-words set peaked at 84.0% balanced honesty and
# only with a 5x loss weight, costing 1.86 points of accuracy, because "contains the" is true in a median 16.3% of windows
# and says little about the NEXT token. Positional concepts are directly readable from the last-token input.
# PREDICTION: balanced honesty at or above 85% at the DEFAULT 1x concept weight, with token accuracy within 1 point of
# 19.68%.
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
export OPENBLAS_NUM_THREADS=2
export CHAT_DATA_DIR="$PWD/data/chat/prepared_mix_ctrl_honest"
LOG=lens/runs/RULES-RICH.txt
{
echo "=== $(date '+%F %T') RICH concepts (18 token + 10 positional), both inputs, 1x concept loss, 3000 steps ==="
STEPS=3000 LR=0.03 POOL=both RICH=1 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/scripts/train_rules.py
echo "=== $(date '+%F %T') RICH DONE rc=$? ==="
} >> $LOG 2>&1
