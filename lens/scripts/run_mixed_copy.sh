#!/bin/bash
# BOTH abilities, one model: 90% of batches from the real chat corpus, 10% from the synthetic copy task, pointer
# pathway, d512, matched split. Nothing else has trained both at once, which is why every arm so far could do exactly
# one thing: the dmix talk model scored 25.52% on language and 0.0% on copying; the pointer-only copy arm scored 95%
# on taught copying and 0% on language.
# PREDICTION, recorded before the run: language accuracy at or above 18% (some loss against 25.52% is expected from the
# 10% of batches diverted) AND held-out copy accuracy at or above 30%.
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
export OPENBLAS_NUM_THREADS=2
export CHAT_DATA_DIR="$PWD/data/chat/prepared_mix_ctrl_honest"
LOG=lens/runs/MIXED-COPY.txt
{
echo "=== $(date '+%F %T') MIXED arm: 90% corpus + 10% copy, pointer, 8000 steps, lr 0.3, GPU ==="
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/scripts/train_copy_task.py \
  --pointer --pointer-qk --corpus-frac 0.9 --train-items 200000 --steps 8000 --batch 256 --lr 0.3 \
  --eval-every 1000 --out mixed_copy_s0 --device gpu
echo "=== $(date '+%F %T') MIXED DONE rc=$? ==="
} >> $LOG 2>&1
