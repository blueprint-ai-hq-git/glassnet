#!/bin/bash
# TOKEN-PAIR / POSITIONAL CONCEPTS. Single change against the 12-honest-concept arm (15.28% accuracy, 84.0% honesty,
# median pair lift 0.98, 23 of 96 rules joining independent concepts).
# Why: with single-token concepts only 16 of 66 concept pairs reached lift 1.5, so semantic wiring had almost no room, and
# the heaviest rule still joined a lift-0.41 pair. Pair-level concepts can be related to each other for a reason.
# PREDICTION: accuracy within 1 point of 15.28%; concept honesty at or above 84%; median rule pair lift at or above 1.5;
# independent-concept rules below 15 of 96. If lift does NOT rise, the concepts are not the reason rules are meaningless
# and the fault is in how the answer layer uses them.
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
export OPENBLAS_NUM_THREADS=2
export CHAT_DATA_DIR="$PWD/data/chat/prepared_mix_ctrl_honest"
LOG=lens/runs/RULES-PAIR2.txt
{
echo "=== $(date '+%F %T') token-pair/positional concepts, 12 distinct concepts (deduped), 3000 steps ==="
STEPS=3000 LR=0.03 POOL=both PAIR=1 CONC_HI=5.0 CONC_LO=1.0 CONC_WARM=800 \
  TAG=pair2 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/scripts/train_rules.py
echo "=== $(date '+%F %T') PAIR DONE rc=$? ==="
} > $LOG 2>&1
