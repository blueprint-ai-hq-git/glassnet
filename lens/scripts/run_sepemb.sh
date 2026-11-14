#!/bin/bash
# SEPARATE EMBEDDING for the copy pathway: the pointer gets its own V x D table, initialised from the loaded one so it
# behaves identically at step zero, but updatable only by the copy objective. Corpus batches then cannot move the space
# the pointer reads.
# Evidence chain (all measured): pointer alone 58.0% held-out; shared space + 90% corpus 0.2%; bounded gate 3.8%;
# unbounded gate 14.8%; FREEZING the pointer's own matrices did not help (0.2%) because the shared table kept moving.
# PREDICTION: held-out copying at or above 30%, language at or above 25%.
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
export OPENBLAS_NUM_THREADS=2
export CHAT_DATA_DIR="$PWD/data/chat/prepared_mix_ctrl_honest"
LOG=lens/runs/SEP-EMB.txt
{
echo "=== $(date '+%F %T') SEPARATE embedding for the copy path: 90% corpus, 12000 steps, lr 0.3 ==="
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/scripts/train_copy_task.py \
  --ckpt-from "$PWD/lens/runs/chat/copy_ponly_s0_final.npz" \
  --pointer --pointer-qk --sep-emb --amp-gate --unset-pointer-only --corpus-frac 0.9 \
  --train-items 200000 --steps 12000 --batch 256 --lr 0.3 --eval-every 2000 --out sepemb_s0 --device gpu
echo "=== $(date '+%F %T') SEP-EMB DONE rc=$? ==="
} >> $LOG 2>&1
