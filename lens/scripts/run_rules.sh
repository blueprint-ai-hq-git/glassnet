#!/bin/bash
# PHASE 2 GATE RUN: concepts -> sparse rules (3 wires each, pruned to 2) -> answer, trained long enough to judge.
# The 300-step smoke run already showed the plumbing works (connections 3 -> 2 after pruning, 96 rules to read, concept
# honesty 80.0% mean with 'of' worst at 56.0%), but 300 steps is not evidence about accuracy.
# PREDICTION, before this run: with the rule layer the held-out next-token accuracy is within 2 points of the ablation
# without it (a 96-rule bottleneck should cost little), connections land at 2 per rule, and concept honesty mean reaches
# 85% or better.
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
export OPENBLAS_NUM_THREADS=2
export CHAT_DATA_DIR="$PWD/data/chat/prepared_mix_ctrl_honest"
LOG=lens/runs/RULES.txt
{
echo "=== $(date '+%F %T') PHASE 2 rule layer, 3000 steps ==="
STEPS=3000 LR=0.30 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/scripts/train_rules.py
echo "=== $(date '+%F %T') RULES DONE rc=$? ==="
} >> $LOG 2>&1
