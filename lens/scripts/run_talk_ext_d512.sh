#!/bin/bash
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"   # resolved from this file, no machine path
# Talk on conversational data only: does the looping stop when the corpus stops repeating itself?
#
# Measured reason (tools/source_repetition.py, this wake): the target token is already visible in the window in
# 38.32% of conversational windows but 51.75% of math/code/book windows, and that code/math/book source is 87% of
# the merged corpus (255.2M of 294.2M tokens). So the merged corpus mostly invites repetition, and a model trained on
# it loops partly because the next-token distribution genuinely repeats.
#
# ONE change against the merged-corpus arms: the training data is the conversational portion only (38.8M tokens,
# 156,520 conversations: hh + oasst1 + ultrachat + orca_math), on its own matched holdout (1,590 validation
# conversations, 1.016%, composition gap -0.24 pp of symbol share). Same architecture, same recipe, same seed.
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
export OPENBLAS_NUM_THREADS=2
CHAT_DATA_DIR="$PWD/data/chat/prepared_ext_honest" taskset -c 2,3 nice -n 19 ionice -c3 \
  .venv-gpu/bin/python3 -u lens/scripts/train_chat.py --d 512 --window 32 --epochs 3 --batch 1024 \
  --lr 0.4 --lr-decay 0.5 --lam-concept 0.3 --lam-act 0.0 --seed 0 --device gpu --assistant-only \
  --train-turn-end --direct --direct-mode tied --max-windows 2000000 \
  --split-file "$PWD/data/chat/prepared_ext_honest/split_matched_v1.npy" \
  --out talk_ext_d512_s0 >> lens/runs/TALK-EXT-D512.txt 2>&1
