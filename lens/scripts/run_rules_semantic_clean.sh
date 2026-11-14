#!/bin/bash
# CLEAN re-run of the semantic-wiring arm. The first two attempts are void as evidence: the first had a scope bug that
# silently kept random wiring (identical 15.28%/84.0% was the tell), and the second overlapped the first, so both wrote
# the same log and the same rules_semantic.npz and the saved weights are identical to the unconstrained model.
# This run uses its own unit name, its own log and its own checkpoint so nothing can be confused again.
# PREDICTION (unchanged): every rule reads a pair with lift >= 1.5, accuracy >= 13.8% (within 1.5 points of 15.28%), and
# the influence-vs-lift correlation is no longer negative (-0.100 before).
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
export OPENBLAS_NUM_THREADS=2
export CHAT_DATA_DIR="$PWD/data/chat/prepared_mix_ctrl_honest"
LOG=lens/runs/RULES-SEMANTIC3.txt
{
echo "=== $(date '+%F %T') semantic wiring CLEAN run, lift >= 1.5, 12 concepts, 3000 steps ==="
STEPS=3000 LR=0.03 POOL=both RICH=1 SEL=1 COOC=1 LIFT_MIN=1.5 CONC_HI=5.0 CONC_LO=1.0 CONC_WARM=800 \
  TAG=semantic3 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/scripts/train_rules.py
echo "=== $(date '+%F %T') SEMANTIC3 DONE rc=$? ==="
} > $LOG 2>&1
