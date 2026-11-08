#!/bin/bash
# 16M windows ungated - the last doubling the corpus allows (~87% of 18.39M windows)
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
CHAT_DATA_DIR="$PWD/data/chat/prepared_mix_ctrl_honest" taskset -c 2,3 nice -n 19 ionice -c3 \
  .venv-gpu/bin/python3 -u lens/scripts/train_chat.py --d 256 --window 32 --epochs 3 --batch 256 \
  --lr 0.4 --lr-decay 0.5 --lam-concept 0.3 --lam-act 0.0 --seed 0 --device gpu --assistant-only \
  --train-turn-end --no-gates --max-windows 16000000 --out datascale_16m_nogate \
  >> lens/runs/DATASCALE-16M-NOGATE.txt 2>&1
