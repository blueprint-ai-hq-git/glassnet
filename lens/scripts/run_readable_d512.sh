#!/bin/bash
# The honest readability arm: no copy path, so the 36 named concepts are the ONLY route to an answer.
#
# Why: measured today, the readable concept path decides only 7.3% of this model's answers
# (docs/READABLE-PATH-EXPLAINS-7PCT.md), and widening the model made that WORSE - concept agreement fell 8.2% -> 4.3%
# while the copy path took all the extra capacity (docs/CAPACITY-VERDICT.md). Fitting the concepts onto a
# copy-trained model costs 18.50-19.17 pp, but that is the price of retrofitting, not the price of a model whose
# concepts were the only option. Nobody has measured the second number. This arm does.
#
# ONE change against the 25.52% baseline: --direct is dropped entirely, so there is no copy path. Everything else is
# identical: d512, window 32, 3 epochs, batch 1024, lr 0.4, assistant-only, matched split, seed 0.
#
# PREDICTION, recorded before the run: accuracy will be far below 25.52% - I expect 6-14% - and every one of the 36
# concepts will be load-bearing, because there is nothing else that can produce an answer. If accuracy lands near the
# baseline, then the copy path was never carrying the model and today's decomposition is wrong. If it lands near the
# 4.11% most-frequent-token baseline, the concept layer at this size cannot carry language at all and readability
# needs a different design, not a different training run.
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
export OPENBLAS_NUM_THREADS=2
CHAT_DATA_DIR="$PWD/data/chat/prepared_mix_ctrl_honest" taskset -c 2,3 nice -n 19 ionice -c3 \
  .venv-gpu/bin/python3 -u lens/scripts/train_chat.py --d 512 --window 32 --epochs 3 --batch 1024 \
  --lr 0.4 --lr-decay 0.5 --lam-concept 0.3 --lam-act 0.0 --seed 0 --device gpu --assistant-only \
  --train-turn-end --max-windows 2000000 --mtp 1 \
  --split-file "$PWD/data/chat/prepared_mix_ctrl_honest/split_matched_v1.npy" \
  --out readable_d512_s0 >> lens/runs/READABLE-D512.txt 2>&1
