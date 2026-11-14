#!/bin/bash
# FACET concepts: 12 concepts chosen as four near-independent facets (shape of last token / content anywhere / position of
# the chat tag / punctuation earlier in the window) so a 2-concept AND-rule can join two things that CAN co-occur.
# Evidence that this is the right fix: with positional/pair concepts the median rule pair lift was 0.72 and the heaviest
# rule was logically impossible (lift 0.00); concepts about the same token are mutually exclusive by construction.
# PREDICTION: median rule pair lift >= 1.2 (vs 0.72 for pairs and 0.98 for single tokens); independent-concept rules at
# most 15 of 96; accuracy within 1.5 points of 15.28%; concept honesty at or above 80%.
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
export OPENBLAS_NUM_THREADS=2
export CHAT_DATA_DIR="$PWD/data/chat/prepared_mix_ctrl_honest"
LOG=lens/runs/RULES-FACET.txt
{
echo "=== $(date '+%F %T') FACET concepts (4 facets x 3), 12 concepts, 3000 steps ==="
STEPS=3000 LR=0.03 POOL=both FACET=1 CONC_HI=5.0 CONC_LO=1.0 CONC_WARM=800 \
  TAG=facet nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/scripts/train_rules.py
echo "=== $(date '+%F %T') FACET DONE rc=$? ==="
} > $LOG 2>&1
