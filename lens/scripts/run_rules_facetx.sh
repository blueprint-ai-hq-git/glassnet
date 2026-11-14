#!/bin/bash
# CROSS-FACET WIRING on top of the facet concept set: a rule may only join two concepts from DIFFERENT facets.
# Evidence: the facet set is the best concept set measured (16.38% accuracy vs 15.28% single-token and 15.40% pair), and
# median rule lift improved to 0.82 with cross-facet rules appearing at the top - but the model's second-heaviest rule was
# still "shape: last token is punctuation AND shape: last token is 6+ chars", lift 0.00, impossible.
# PREDICTION: median rule pair lift >= 1.2; ZERO rules joining logically impossible pairs; accuracy within 1 point of
# 16.38%; independent-concept rules at most 15 of 96.
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
export OPENBLAS_NUM_THREADS=2
export CHAT_DATA_DIR="$PWD/data/chat/prepared_mix_ctrl_honest"
LOG=lens/runs/RULES-FACETX.txt
{
echo "=== $(date '+%F %T') FACET concepts + cross-facet wiring, 3000 steps ==="
STEPS=3000 LR=0.03 POOL=both FACET=1 CROSSFACET=1 CONC_HI=5.0 CONC_LO=1.0 CONC_WARM=800 \
  TAG=facetx nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/scripts/train_rules.py
echo "=== $(date '+%F %T') FACETX DONE rc=$? ==="
} > $LOG 2>&1
