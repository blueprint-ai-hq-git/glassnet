#!/bin/bash
# The 12 train-probe-selected concepts at concept loss x5.
# Why: with the SAME 12 concepts at 1x the model scored 16.65% accuracy and only 71.8% balanced honesty, although their
# train-split probes were 96-100%. So the concepts are not limited by the concept SET any more - they are limited by the
# training objective: the concept loss is one term beside a token cross-entropy several times larger, and the embedding
# table keeps moving underneath the concept weights. Raising the weight is the cheapest test of that claim.
# PREDICTION: balanced honesty at or above 90%, token accuracy between 14% and 16.5% (i.e. it costs at most 2.7 points
# against the 16.65% at 1x). If honesty stays under 80% at 5x, the objective is the binding constraint and the next arm
# must train the concept layer to honesty FIRST and then hold it while the rules learn.
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
export OPENBLAS_NUM_THREADS=2
export CHAT_DATA_DIR="$PWD/data/chat/prepared_mix_ctrl_honest"
LOG=lens/runs/RULES-HONEST12-C5.txt
{
echo "=== $(date '+%F %T') HONEST 12 concepts at concept loss x5, both inputs, 3000 steps ==="
STEPS=3000 LR=0.03 POOL=both RICH=1 SEL=1 CONC_W=5.0 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/scripts/train_rules.py
echo "=== $(date '+%F %T') HONEST12-C5 DONE rc=$? ==="
} >> $LOG 2>&1
