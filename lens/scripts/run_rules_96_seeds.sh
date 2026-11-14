#!/bin/bash
# RULE-COUNT CLAIM UNDER 3 SEEDS. The 24-rule configuration measured 15.08% +/- 0.46 over three seeds. The claim that the
# 24-rule layer costs ~1.4 points against a 96-rule layer came from a SINGLE seed each, and today's noise measurement showed
# differences under 0.88 points are not distinguishable. This arm re-runs 96 rules under the identical current recipe
# (11 facet concepts after prevalence selection, cross-facet wiring, answer-row L1 0.02) on three seeds.
# PREDICTION: 96-rule mean accuracy 15.5-16.5%. If the gap against 15.08% is at least 0.9 points (2x the seed std), the
# rule-count cost is real; if the means overlap within their spread, the "24 rules" recommendation is free and today's
# -1.15/-1.40 claims must be withdrawn.
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
export OPENBLAS_NUM_THREADS=2
export CHAT_DATA_DIR="$PWD/data/chat/prepared_mix_ctrl_honest"
LOG=lens/runs/RULES-96-SEEDS.txt
{
for SD in 0 1 2; do
  echo "=== $(date '+%F %T') 96 rules, SEED $SD, 11 facet concepts, cross-facet, AR_L1 0.02 ==="
  STEPS=3000 LR=0.03 POOL=both FACET=1 FACET_SEL=1 CROSSFACET=1 RULES=96 AR_L1=0.02 CONC_HI=5.0 CONC_LO=1.0 \
    CONC_WARM=800 SEED=$SD TAG=r96_s$SD nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/scripts/train_rules.py
done
echo "=== $(date '+%F %T') RULES96 ALL SEEDS DONE ==="
} > $LOG 2>&1
