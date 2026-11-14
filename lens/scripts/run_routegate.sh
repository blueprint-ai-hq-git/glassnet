#!/bin/bash
# ROUTE, NOT ADD. The diagnostic says the pointer never loses its aim (0.77 mass on the right slot vs 0.031 chance, and
# 58-63% right on its own) and loses only the sum against the other pathway. So switch between the two readouts on the
# pointer's own sharpness instead of adding them and hoping the smaller voice is heard.
# PREDICTION: held-out copying at or above 30%, language at or above 25%, judged on the mean of the last three
# checkpoints (the rule adopted after ranking an arm on a single mid-run checkpoint).
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
export OPENBLAS_NUM_THREADS=2
export CHAT_DATA_DIR="$PWD/data/chat/prepared_mix_ctrl_honest"
LOG=lens/runs/ROUTE-GATE.txt
{
echo "=== $(date '+%F %T') ROUTE-GATE: switch on pointer sharpness, 90% corpus, 12000 steps ==="
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/scripts/train_copy_task.py \
  --ckpt-from "$PWD/lens/runs/chat/copy_ponly_s0_final.npz" \
  --pointer --pointer-qk --route-gate --unset-pointer-only --corpus-frac 0.9 \
  --train-items 200000 --steps 12000 --batch 256 --lr 0.3 --eval-every 2000 --out routegate_s0 --device gpu
echo "=== $(date '+%F %T') ROUTE-GATE DONE rc=$? ==="
} >> $LOG 2>&1
