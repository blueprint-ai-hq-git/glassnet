#!/bin/bash
# Capacity test: is the fair-split accuracy limited by model width?
#
# Why this arm exists: today's synthesis (docs/SELFCTX-FINAL-VERDICT.md) is that the loop is a decoding artefact with
# a working fix, while the CONTENT is a model-and-data problem. Four loop levers failed. So the next investment is
# content and accuracy, and the first question is whether we are capacity-limited at all.
#
# ONE change against the 25.52% baseline (lens/runs/MATCHED-D512.txt:65): width d=512 -> d=768, matching the
# elsewhere-measured pattern that our capacity sits well under the 50M cap. Params: 15.57M -> 29.42M
# (emb 9.22M + concept 0.88M + answer 0.44M + dmix 18.87M), so it stays under the cap with margin.
#
# PREDICTION, recorded before the run: if capacity binds, d=768 should beat 25.52% by 1-3 pp on the matched split at
# the same 3 epochs. If it lands within noise, capacity is not the limit and the limit is the data or the task.
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
export OPENBLAS_NUM_THREADS=2
CHAT_DATA_DIR="$PWD/data/chat/prepared_mix_ctrl_honest" taskset -c 2,3 nice -n 19 ionice -c3 \
  .venv-gpu/bin/python3 -u lens/scripts/train_chat.py --d 768 --window 32 --epochs 3 --batch 1024 \
  --lr 0.4 --lr-decay 0.5 --lam-concept 0.3 --lam-act 0.0 --seed 0 --device gpu --assistant-only \
  --train-turn-end --direct --direct-mode tied --max-windows 2000000 --mtp 1 \
  --split-file "$PWD/data/chat/prepared_mix_ctrl_honest/split_matched_v1.npy" \
  --out matched_d768_s0 >> lens/runs/MATCHED-D768.txt 2>&1
