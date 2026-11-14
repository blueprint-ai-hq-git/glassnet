#!/bin/bash
# PHASE B of the two-phase recipe: start from the copy-only checkpoint (58.0% held-out copying), FREEZE the pointer,
# and teach language on top with 90% corpus batches.
# Evidence for this design: the 50/50 mixture reached 100% taught copying but plateaued at 8.5% held-out, exactly the
# falsifier recorded in docs/history/MIXED-COPY-FIRST.md. A copy-only model reaches 58.0%. So learn the operation first,
# then protect it while language arrives.
# PREDICTION, before the run: language at or above 25% on the matched harness AND held-out copying at or above 40%
# (the frozen pointer should retain most of the 58.0% it arrives with).
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
export OPENBLAS_NUM_THREADS=2
export CHAT_DATA_DIR="$PWD/data/chat/prepared_mix_ctrl_honest"
LOG=lens/runs/PHASE-B.txt
{
echo "=== $(date '+%F %T') PHASE B: from copy_ponly_s0_final, pointer frozen, 90% corpus, 12000 steps ==="
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/scripts/train_copy_task.py \
  --ckpt-from "$PWD/lens/runs/chat/copy_ponly_s0_final.npz" \
  --pointer --pointer-qk --freeze-pointer --unset-pointer-only --corpus-frac 0.9 \
  --train-items 200000 --steps 12000 --batch 256 --lr 0.3 --eval-every 2000 --out phaseb_s0 --device gpu
echo "=== $(date '+%F %T') PHASE B DONE rc=$? ==="
} >> $LOG 2>&1
