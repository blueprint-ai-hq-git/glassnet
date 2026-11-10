#!/bin/bash
# Retrain the readable concept/answer architecture on the MATCHED validation split.
#
# Why this arm exists: every held-out number in this repo so far was measured on the shipped split, whose
# validation conversations sit at the code-heavy end of the corpus (measured composition gap +2.65 pp of symbol
# share, docs/MATCHED-SPLIT.md). That split is also the model's EASIEST region (33.00% against 17-25% in the
# conversational regions, docs/CORRECTION-TAIL-IS-EASIEST.md), so no number so far is a within-distribution
# generalisation number. This run uses the conversation-hash holdout instead, so validation is drawn from the
# same mixture as training.
#
# Recipe is IDENTICAL to run_gpu_d512.sh except for the split and the output prefix, so the only changed thing
# is the split. Cores 2,3 are used because run 9 is pinned to 0,1.
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
export OPENBLAS_NUM_THREADS=2
CHAT_DATA_DIR="$PWD/data/chat/prepared_mix_ctrl_honest" taskset -c 2,3 nice -n 19 ionice -c3 \
  .venv-gpu/bin/python3 -u lens/scripts/train_chat.py --d 512 --window 32 --epochs 3 --batch 1024 \
  --lr 0.4 --lr-decay 0.5 --lam-concept 0.3 --lam-act 0.0 --seed 0 --device gpu --assistant-only \
  --train-turn-end --direct --direct-mode tied --max-windows 2000000 \
  --split-file "$PWD/data/chat/prepared_mix_ctrl_honest/split_matched_v1.npy" \
  --out matched_d512_s0 >> lens/runs/MATCHED-D512.txt 2>&1
