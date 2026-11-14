#!/bin/bash
# CONCEPT SELECTION BY DATA: drop concepts whose label never occurs, then retrain the best configuration.
# Measured: 'shape: last token is capitalised' occurs in 0.00% of 20,000 training windows (lowercased corpus), so its neuron
# was reported as a "dead concept at 50.0% honesty" when in fact the label was empty and 50.0% was the only possible value.
# A concept set must be checked against the data before it enters the model, the same way token concepts were.
# PREDICTION: exactly 1 concept dropped (capitalised); accuracy within 0.5 points of 15.78%; mean concept honesty at or
# above 76.5%; NO concept at exactly 50.0% honesty.
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
export OPENBLAS_NUM_THREADS=2
export CHAT_DATA_DIR="$PWD/data/chat/prepared_mix_ctrl_honest"
LOG=lens/runs/RULES-FACETSEL.txt
{
echo "=== $(date '+%F %T') facet concepts filtered by TRAIN prevalence, 24 rules, answer-row L1, 3000 steps ==="
STEPS=3000 LR=0.03 POOL=both FACET=1 FACET_SEL=1 CROSSFACET=1 RULES=24 AR_L1=0.02 CONC_HI=5.0 CONC_LO=1.0 \
  CONC_WARM=800 TAG=facetsel nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/scripts/train_rules.py
echo "=== $(date '+%F %T') FACETSEL DONE rc=$? ==="
} > $LOG 2>&1
