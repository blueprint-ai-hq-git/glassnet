#!/bin/bash
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"   # resolved from this file, no machine path
# LANGUAGE FIRST, COPY LAST. The three-seed run showed the trade-off explicitly: held-out copying is best EARLY and
# degrades as language improves (63.7% mean at step 2,000 across seeds 0/2/3, falling to 26.9% by step 12,000 while
# language climbs from ~16% to 25.4%). So train language to convergence first, then spend a short second stage on the
# mixture with a low learning rate, which is when the copy operation generalises best.
# PREDICTION: final held-out copying at or above 50% with language at or above 24%.
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
export OPENBLAS_NUM_THREADS=2
export CHAT_DATA_DIR="$PWD/data/chat/prepared_mix_ctrl_honest"
LOG=lens/runs/LANGUAGE-FIRST.txt
{
echo "=== $(date '+%F %T') STAGE 1: language only, 10000 steps ==="
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/scripts/train_copy_task.py \
  --ckpt-from "$PWD/lens/runs/chat/copy_ponly_s0_final.npz" \
  --pointer --pointer-qk --route-gate --unset-pointer-only --corpus-frac 1.0 \
  --train-items 200000 --steps 10000 --batch 256 --lr 0.3 --eval-every 2500 --out langfirst_stage1 --device gpu
echo "=== $(date '+%F %T') STAGE 2: short mixture at low lr, 2500 steps ==="
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/scripts/train_copy_task.py \
  --ckpt-from "$PWD/lens/runs/chat/langfirst_stage1_final.npz" \
  --pointer --pointer-qk --route-gate --unset-pointer-only --corpus-frac 0.5 \
  --train-items 200000 --steps 2500 --batch 256 --lr 0.05 --eval-every 500 --out langfirst_stage2 --device gpu
echo "=== $(date '+%F %T') LANGUAGE-FIRST DONE rc=$? ==="
} >> $LOG 2>&1
