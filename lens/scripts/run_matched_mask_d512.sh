#!/bin/bash
# The targeted fix for the punctuation loop, on the fair (matched) validation split.
#
# Evidence this acts on, measured not guessed: the loop comes from the COPY path. On `the capital of france is`
# the concept path's symbol probability stays at 0.007-0.008 for all 14 generated tokens while the copy path climbs
# 0.021 -> 0.965, and because each emitted symbol lands back in the window the echo feeds itself
# (docs/SYMBOL-FORENSICS.md, tools/symbol_forensics.py).
#
# ONE change against the matched-split baseline that scored 25.52% (lens/runs/MATCHED-D512.txt:65): the copy path
# may not emit pure-symbol tokens. The 36 concept neurons keep that right, so punctuation stays possible when it is
# meant. Engine op gradient-checked first: max abs 1.839e-10, max rel 2.691e-10, masked columns exactly zero.
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
export OPENBLAS_NUM_THREADS=2
CHAT_DATA_DIR="$PWD/data/chat/prepared_mix_ctrl_honest" taskset -c 2,3 nice -n 19 ionice -c3 \
  .venv-gpu/bin/python3 -u lens/scripts/train_chat.py --d 512 --window 32 --epochs 3 --batch 1024 \
  --lr 0.4 --lr-decay 0.5 --lam-concept 0.3 --lam-act 0.0 --seed 0 --device gpu --assistant-only \
  --train-turn-end --direct --direct-mode tied --max-windows 2000000 \
  --split-file "$PWD/data/chat/prepared_mix_ctrl_honest/split_matched_v1.npy" \
  --copy-symbol-mask \
  --out matched_mask_d512_s0 >> lens/runs/MATCHED-MASK-D512.txt 2>&1
