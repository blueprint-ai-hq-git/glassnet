#!/bin/bash
# SEMANTIC WIRING: rules may only connect two concepts that co-occur in training data (lift >= 1.5, counts >= 20).
# Measured defect being fixed: in the unconstrained model 23 of 96 rules read statistically independent concepts, 5 of the
# 20 most influential ones included, and three rules joined logically impossible pairs (lift 0.00). Median pair lift across
# all 96 rules was 0.98 - the wiring was, on average, exactly independence.
# PREDICTION: every rule reads a pair with lift >= 1.5 (checked post-hoc by tools/rule_semantics.py), held-out accuracy
# within 1.5 points of the 15.28% unconstrained baseline (i.e. >= 13.8%), and the correlation between rule influence and
# pair lift turns POSITIVE (it is -0.100 now).
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
export OPENBLAS_NUM_THREADS=2
export CHAT_DATA_DIR="$PWD/data/chat/prepared_mix_ctrl_honest"
LOG=lens/runs/RULES-SEMANTIC.txt
{
echo "=== $(date '+%F %T') semantic wiring: rules only join co-occurring concepts (lift >= 1.5), 12 concepts, 3000 steps ==="
STEPS=3000 LR=0.03 POOL=both RICH=1 SEL=1 COOC=1 LIFT_MIN=1.5 CONC_HI=5.0 CONC_LO=1.0 CONC_WARM=800   TAG=semantic nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/scripts/train_rules.py
echo "=== $(date '+%F %T') SEMANTIC DONE rc=$? ==="
} >> $LOG 2>&1
