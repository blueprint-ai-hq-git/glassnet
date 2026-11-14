#!/bin/bash
# CONFIDENCE-GATED pointer: the pointer's contribution is scaled by how sharply it points (2 learned parameters reading
# the maximum position weight). From the copy-only checkpoint, 90% corpus batches, 12,000 steps.
# Evidence chain: pointer alone 58.0% held-out; + a corpus-trained pathway 0.2-8.5%; freezing the pointer does NOT help
# (0.2%). A fixed weight cannot say "trust the pointer when it is sure" - this gate can.
# PREDICTION: language >= 25% AND held-out copying >= 30%.
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
export OPENBLAS_NUM_THREADS=2
export CHAT_DATA_DIR="$PWD/data/chat/prepared_mix_ctrl_honest"
LOG=lens/runs/CONF-GATE.txt
{
echo "=== $(date '+%F %T') CONF-GATED pointer: 90% corpus, 12000 steps, lr 0.3 ==="
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/scripts/train_copy_task.py \
  --ckpt-from "$PWD/lens/runs/chat/copy_ponly_s0_final.npz" \
  --pointer --pointer-qk --conf-gate --unset-pointer-only --corpus-frac 0.9 \
  --train-items 200000 --steps 12000 --batch 256 --lr 0.3 --eval-every 2000 --out confgate_s0 --device gpu
echo "=== $(date '+%F %T') CONF GATE DONE rc=$? ==="
} >> $LOG 2>&1
