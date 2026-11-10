#!/bin/bash
# Copy-pressure penalty: the first arm aimed at the measured mechanism instead of a symptom.
#
# Evidence: emitted tokens are already visible in the window 74-81% of the time against 7-9% justified by
# frequency, and the copy path's probability mass on visible tokens is 30.8-48.4% (docs/COPY-ECHO.md). The rate
# GROWS with training: the 6-epoch 37.37% model echoes the previous token 61.5% of the time, the 3-epoch models
# 0.0% and 7.3%. The symbol mask proved that banning one token class only relocates the loop
# (docs/SYMBOL-MASK-VERDICT.md), so this penalises the echo itself, whatever token it is made of.
#
# ONE change against the matched-split baseline that scored 25.52% (lens/runs/MATCHED-D512.txt:65):
# --lam-copy-penalty 2.0. The measured copy mass at initialisation is about 0.31, so the term contributes about
# 0.62 against a cross-entropy near 4.5 - roughly 14% of the loss, enough to push the mechanism without burying
# the accuracy term. Gradient-checked first: worst abs 1.393e-11, worst rel 2.169e-09.
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
export OPENBLAS_NUM_THREADS=2
CHAT_DATA_DIR="$PWD/data/chat/prepared_mix_ctrl_honest" taskset -c 2,3 nice -n 19 ionice -c3 \
  .venv-gpu/bin/python3 -u lens/scripts/train_chat.py --d 512 --window 32 --epochs 3 --batch 1024 \
  --lr 0.4 --lr-decay 0.5 --lam-concept 0.3 --lam-act 0.0 --seed 0 --device gpu --assistant-only \
  --train-turn-end --direct --direct-mode tied --max-windows 2000000 \
  --split-file "$PWD/data/chat/prepared_mix_ctrl_honest/split_matched_v1.npy" \
  --lam-copy-penalty 2.0 \
  --out matched_copy_d512_s0 >> lens/runs/MATCHED-COPY-D512.txt 2>&1
