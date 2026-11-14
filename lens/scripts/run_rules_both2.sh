#!/bin/bash
# BOTH inputs again, with the ablation fixed. The first run gave WITH-rules 19.68% (best of the three input choices) and
# concept honesty 79.2%, then crashed in the ablation because forward_abl() did not know about the concatenated input.
# The numbers that survived are real; this rerun completes the gate so the ablation price is measured on the same terms.
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
export OPENBLAS_NUM_THREADS=2
export CHAT_DATA_DIR="$PWD/data/chat/prepared_mix_ctrl_honest"
LOG=lens/runs/RULES-BOTH2.txt
{
echo "=== $(date '+%F %T') BOTH inputs, ablation fixed, 3000 steps, lr 0.03 ==="
STEPS=3000 LR=0.03 POOL=both nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/scripts/train_rules.py
echo "=== $(date '+%F %T') BOTH2 DONE rc=$? ==="
} >> $LOG 2>&1
