#!/bin/bash
# d1024 AT MATCHED TOKENS-PER-PARAMETER (2026-11-13 19:15) - caveat 2 from docs/D1024-BEATS-D512.md.
#
# MEASURED: d1024 (47,468,238 params) reached 24.36 / 28.14 / 29.38 by position at epochs 1/2/3 against the d512 reference's
# 19.69 / 24.26 / 25.52.
#
# THE CAVEAT: the trainer's own diagnostic prints "tokens per parameter: 1.35 (UNDER-TRAINED)" for d1024 against 8.91 ("adequate")
# for the d512 reference - the same 2,000,000-window budget spread over 6.6x more parameters. So the +3.86 is measured on a
# data-starved model, and the gap could be either an understatement or an artefact.
#
# THE ARITHMETIC OF MATCHING, from the trainer's own numbers: ratio = (windows x 32) / params. d1024 at 2,000,000 windows gives
# 64,000,000 / 47,468,238 = 1.348, which is the printed 1.35. To reach the reference's 8.91 the same windows-per-epoch must be run
# 8.91 / 1.348 = 6.6 times, so 7 epochs at the identical per-epoch budget. Same data, same order, just enough of it.
#
# PREDICTION, WRITTEN BEFORE THE RUN:
#   P1  d1024 at 7 epochs beats its own 3-epoch 29.38% by at least 1.5 points, i.e. >= 30.88%;
#   P2  the per-epoch curve stays monotone (no epoch below the previous best by more than 0.5), i.e. this is not a mid-run collapse;
#   P3  the trainer prints tokens-per-parameter >= 8.9 for this run, proving the match is real and not assumed.
# FALSIFIER: if 7 epochs fails to beat 29.38% by 1.0 point, adding data does not help this model and the 3-epoch gap of +3.86 must be
# described as a comparison between two under-trained sizes rather than evidence about width.
#
# Cost: 7 epochs at ~30 min each = ~3.5 hours. A checkpoint is written every epoch, so an interruption loses at most one epoch and
# the 3-epoch checkpoints stay untouched (separate output name).
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
export OPENBLAS_NUM_THREADS=2
while pgrep -f "train_chat.py" > /dev/null; do sleep 30; done
CHAT_DATA_DIR="$PWD/data/chat/prepared_mix_ctrl_honest" taskset -c 2,3 nice -n 19 ionice -c3 \
  .venv-gpu/bin/python3 -u lens/scripts/train_chat.py --d 1024 --window 32 --epochs 7 --batch 512 \
  --lr 0.4 --lr-decay 0.5 --lam-concept 0.3 --lam-act 0.0 --seed 0 --device gpu --assistant-only \
  --train-turn-end --direct --direct-mode tied --max-windows 2000000 \
  --split-file "$PWD/data/chat/prepared_mix_ctrl_honest/split_matched_v1.npy" \
  --out d1024_e7_s0 > logs/d1024/d1024_e7_s0_r1.log 2>&1
echo "d1024_e7 rc=$?"
echo "D1024-MATCHED COMPLETE"
