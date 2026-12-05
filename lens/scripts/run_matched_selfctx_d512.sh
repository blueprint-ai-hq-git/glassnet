#!/bin/bash
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"   # resolved from this file, no machine path
# Exposure-bias training: the arm the feedback finding points to.
#
# Measured cause (docs/FEEDBACK-LOOP-MECHANISM.md): the loop is autoregressive feedback, not data. Share of emitted
# tokens already in the window rises from 6.2% (steps 1-4) to 96.9% (steps 9-12) for the conversational model and
# 28.1% -> 90.6% for the merged one. Three data-side explanations were falsified first: corpus repetition rate,
# boilerplate density, and memorisation (0.0% of generated 16-grams appear verbatim in the training corpus).
#
# So the model must be trained on the situation it meets at generation time: windows whose last tokens are its OWN
# greedy predictions. --self-context-rounds 8 rolls the window forward 8 tokens of the model's own output, and
# --self-context-frac 0.5 makes half the steps do that. Cost is 1 + 0.5*8 = 5x the forward passes per step, which is
# why this arm runs ~2.4x slower per epoch than the 205 s baseline.
#
# PREDICTION, recorded before running: the copy rate at generation steps 9-24 will be LOWER than the 90-97% measured
# on the current models, repetition runs will be shorter, and validation accuracy will cost a little.
#
# ONE change against the matched-split baseline that scored 25.52% (lens/runs/MATCHED-D512.txt:65).
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
export OPENBLAS_NUM_THREADS=2
CHAT_DATA_DIR="$PWD/data/chat/prepared_mix_ctrl_honest" taskset -c 2,3 nice -n 19 ionice -c3 \
  .venv-gpu/bin/python3 -u lens/scripts/train_chat.py --d 512 --window 32 --epochs 3 --batch 1024 \
  --lr 0.4 --lr-decay 0.5 --lam-concept 0.3 --lam-act 0.0 --seed 0 --device gpu --assistant-only \
  --train-turn-end --direct --direct-mode tied --max-windows 2000000 --mtp 1 \
  --self-context-frac 0.5 --self-context-rounds 8 \
  --split-file "$PWD/data/chat/prepared_mix_ctrl_honest/split_matched_v1.npy" \
  --out matched_selfctx_d512_s0 >> lens/runs/MATCHED-SELFCTX-D512.txt 2>&1
