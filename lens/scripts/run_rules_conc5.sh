#!/bin/bash
# Concept loss x5. Under the honest metric the concepts average 64.9% balanced accuracy and five of them sit at ~50%,
# which is a dead neuron. If they are merely under-weighted in a loss dominated by token cross-entropy, raising the
# concept weight should wake them without costing token accuracy.
# PREDICTION: balanced concept honesty at or above 75%, token accuracy within 1 point of 19.68%.
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
export OPENBLAS_NUM_THREADS=2
export CHAT_DATA_DIR="$PWD/data/chat/prepared_mix_ctrl_honest"
LOG=lens/runs/RULES-CONC5.txt
{
echo "=== $(date '+%F %T') concept loss x5, both inputs, 3000 steps, lr 0.03 ==="
STEPS=3000 LR=0.03 POOL=both CONC_W=5.0 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/scripts/train_rules.py
echo "=== $(date '+%F %T') CONC5 DONE rc=$? ==="
} >> $LOG 2>&1
