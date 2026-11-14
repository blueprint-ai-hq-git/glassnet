#!/bin/bash
# BREAK RULE REDUNDANCY. Under TIED answers every rule's row is the sum of its concepts' rows, so two rules with the SAME
# wire pair have IDENTICAL answer rows - and per-rule ablation showed median 0.000 (every rule dispensable) on all 3 seeds.
# Single change: sample rule wire-sets WITHOUT replacement so no two rules share a concept pair (23 concepts give 52
# cross-facet pairs, plenty for 24 rules).
# PREDICTION: accuracy within 0.5 points of 15.44% +/- 0.22; median per-rule ablation loss ABOVE 0.10 (rule necessity
# returns); no duplicate wire pairs in the model.
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
export OPENBLAS_NUM_THREADS=2
export CHAT_DATA_DIR="$PWD/data/chat/prepared_mix_ctrl_honest"
LOG=lens/runs/RULES-DISTINCT.txt
{
for SD in 0 1 2; do
  echo "=== $(date '+%F %T') TIED + DISTINCT rule pairs, 23 concepts, 24 rules, SEED $SD ==="
  STEPS=3000 LR=0.03 POOL=both FACET=1 FACET_SEL=1 FACET_C=24 CROSSFACET=1 DISTINCT_PAIRS=1 RULES=24 AR_L1=0.02 \
    TIED=1 CONC_HI=5.0 CONC_LO=1.0 CONC_WARM=800 SEED=$SD TAG=distinct_s$SD \
    nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/scripts/train_rules.py
done
echo "=== $(date '+%F %T') DISTINCT ALL SEEDS DONE ==="
} > $LOG 2>&1
