#!/bin/bash
# SPARSE RULE LAYER: 12 rules instead of 96, cross-facet wiring, everything else identical to the 16.45% arm.
# Why: tools/rule_ablation.py measured that the median rule removed on its own costs 0.000 accuracy points - about 10 of
# 96 rules carry the model and 86 are inert despite the L1 penalty. A model whose every rule matters is a stronger
# readability claim than one where a human must read 96 rules to find the 10 that count.
# PREDICTION: accuracy 14-16% (48 rules, between 13.90% at 12 and 16.45% at 96); median per-rule ablation loss above 0.05
# points, i.e. rules stop being individually dispensable; zero contradictory rules (cross-facet wiring).
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
export OPENBLAS_NUM_THREADS=2
export CHAT_DATA_DIR="$PWD/data/chat/prepared_mix_ctrl_honest"
LOG=lens/runs/RULES-SPARSE48.txt
{
echo "=== $(date '+%F %T') SPARSE 48 rules, facet concepts, cross-facet wiring, 3000 steps ==="
STEPS=3000 LR=0.03 POOL=both FACET=1 CROSSFACET=1 RULES=48 CONC_HI=5.0 CONC_LO=1.0 CONC_WARM=800 \
  TAG=sparse48 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/scripts/train_rules.py
echo "=== $(date '+%F %T') SPARSE48 DONE rc=$? ==="
} > $LOG 2>&1
