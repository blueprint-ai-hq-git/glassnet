#!/bin/bash
# REPLACE the dmix echo path with the pointer in the real talk model, and measure both things that matter.
#
# Why a replacement rather than a gate: two attempts to let the pointer share the output with dmix failed - a learned
# per-token gate gave 0.7% held-out and path dropout (pointer alone on half the batches) gave 1.3%, against 58.0% for the
# pointer alone. A shared gate cannot express "trust the pointer for words I never memorised", and the echo path wins on
# the training distribution every time. So the question is now: what does dmix actually contribute?
#   - if language accuracy holds near 25.52% without it, dmix was never needed for language and the pointer replaces it;
#   - if language collapses, dmix carries more than copying and must stay with a content-dependent gate instead.
# PREDICTION, recorded before the run: matched-split accuracy between 20% and 25.52% (some loss accepted), and the
# copy benchmark above 30% held-out. Below 20% means dmix does more than copy.
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
export OPENBLAS_NUM_THREADS=2
LOG=lens/runs/PTR-TALK.txt
{
echo "=== $(date '+%F %T') talk model with POINTER instead of dmix, d512, 3 epochs, matched split ==="
CHAT_DATA_DIR="$PWD/data/chat/prepared_mix_ctrl_honest" nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u \
  lens/scripts/train_chat.py --d 512 --window 32 --epochs 3 --batch 1024 --lr 0.4 --lr-decay 0.5 \
  --lam-concept 0.3 --lam-act 0.0 --seed 0 --device gpu --assistant-only --train-turn-end \
  --pointer --pointer-qk --max-windows 2000000 --mtp 1 \
  --split-file "$PWD/data/chat/prepared_mix_ctrl_honest/split_matched_v1.npy" --out ptr_talk_s0
echo "=== $(date '+%F %T') PTR TALK DONE rc=$? ==="
} >> $LOG 2>&1
