#!/bin/bash
# SPARSITY ON THE RULE->ANSWER ROWS. Single change against the 24-rule arm (15.30% accuracy, median per-rule ablation
# loss 0.350, one rule worth -0.650 i.e. actively harmful).
# Why: the existing L1 only shrinks concept->rule wires, so a rule can carry full answer weights while contributing nothing.
# Putting pressure on the answer rows lets the objective kill a whole rule instead of merely thinning its inputs.
# PREDICTION: accuracy within 0.5 points of 15.30%; the harmful rule's per-rule loss moves to >= 0 (no rule raises accuracy
# when removed); median per-rule loss at or above 0.350; and at least one rule's answer row visibly shrinks.
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
export OPENBLAS_NUM_THREADS=2
export CHAT_DATA_DIR="$PWD/data/chat/prepared_mix_ctrl_honest"
LOG=lens/runs/RULES-ARL1.txt
{
echo "=== $(date '+%F %T') 24 rules + L1 on answer rows (AR_L1=0.02), 3000 steps ==="
STEPS=3000 LR=0.03 POOL=both FACET=1 CROSSFACET=1 RULES=24 AR_L1=0.02 CONC_HI=5.0 CONC_LO=1.0 CONC_WARM=800 \
  TAG=arl1 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/scripts/train_rules.py
echo "=== $(date '+%F %T') ARL1 DONE rc=$? ==="
} > $LOG 2>&1
