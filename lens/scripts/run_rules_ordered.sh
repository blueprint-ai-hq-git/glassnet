#!/bin/bash
# ORDER-PRESERVING rule layer. The mean-pooled version scored 5.42% and the trivial "always the most common token"
# baseline also scores 5.42%, so it had learned only the frequency prior. Cause: mean pooling over 32 tokens destroys
# word order, and no amount of rule structure recovers what the input no longer contains. This run feeds the rule layer
# the LAST-TOKEN embedding, which is the position that actually determines the next token.
# PREDICTION: beats the printed trivial baseline by at least 1 point, with the same readability numbers
# (2 connections per rule after pruning, 96 rules, concept honesty reported).
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
export OPENBLAS_NUM_THREADS=2
export CHAT_DATA_DIR="$PWD/data/chat/prepared_mix_ctrl_honest"
LOG=lens/runs/RULES-ORDERED.txt
{
for i in $(seq 1 90); do systemctl --user is-active --quiet glassnet-rules-low || break; sleep 20; done
echo "=== $(date '+%F %T') PHASE 2 rule layer, ORDER PRESERVED (last-token pool), 3000 steps, lr 0.03 ==="
STEPS=3000 LR=0.03 POOL=last nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/scripts/train_rules.py
echo "=== $(date '+%F %T') RULES ORDERED DONE rc=$? ==="
} >> $LOG 2>&1
