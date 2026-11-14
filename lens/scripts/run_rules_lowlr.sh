#!/bin/bash
# The 3000-step rule run at Adam lr 0.30 rose after step 1500 (6.3455 -> 5.8448 -> 5.9712 -> 6.2648). A loss that turns
# upward on a fixed mixture is the optimiser overshooting, not the model converging, so the same recipe runs at lr 0.03.
# PREDICTION: loss keeps falling to the end and the with-rules accuracy is at least as good as the lr 0.30 run's.
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
export OPENBLAS_NUM_THREADS=2
export CHAT_DATA_DIR="$PWD/data/chat/prepared_mix_ctrl_honest"
LOG=lens/runs/RULES-LOWLR.txt
{
echo "=== $(date '+%F %T') waiting for the lr 0.30 rule run to finish ==="
for i in $(seq 1 90); do
  systemctl --user is-active --quiet glassnet-rules || break
  sleep 20
done
echo "=== $(date '+%F %T') PHASE 2 rule layer, 3000 steps, lr 0.03 ==="
STEPS=3000 LR=0.03 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/scripts/train_rules.py
echo "=== $(date '+%F %T') RULES LOWLR DONE rc=$? ==="
} >> $LOG 2>&1
