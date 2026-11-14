#!/bin/bash
# d1024 SEEDS 1 AND 2 (2026-11-13 18:20) - caveat 1 from docs/D1024-BEATS-D512.md.
#
# MEASURED: d1024 (47,468,238 params) reached 24.36 / 28.14 / 29.38 by position at epochs 1/2/3 against the d512 reference's
# 19.69 / 24.26 / 25.52. The prediction (>= 28.0 at epoch 3) passed at 29.38.
#
# THE CAVEAT THIS RUN ADDRESSES: that comparison is ONE run per side. The gap is +3.86 to +4.67 and consistent across three epochs,
# but a single run cannot separate "width helps" from "this seed was lucky".
#
# ARMS: d1024, seeds 1 and 2, identical recipe (batch 512, lr 0.4 -> 0.2, 3 epochs, matched split, --direct --direct-mode tied, no
# route). Each epoch writes a checkpoint, so an interruption costs at most one epoch.
#
# PREDICTION, WRITTEN BEFORE THE RUN: seeds 1 and 2 both land within 1.5 points of seed 0's epoch-3 29.38%, i.e. >= 27.88%, giving a
# three-seed mean at or above 28.5%.
# FALSIFIER: if any seed falls below 26.0%, the +3.86 is seed-specific rather than a property of the width, and the doc must be
# corrected to say the effect is not established.
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
export OPENBLAS_NUM_THREADS=2
# FIX 2026-11-13 18:55: seeds 1 and 2 died with 'train_chat.py: error: unrecognized arguments: DISK 4/GlassNet/...' because
# this project path contains a SPACE and I wrote --split-file $PWD/... unquoted, so bash split the path into three arguments.
# Seed 0 worked only because run_d1024.sh has it quoted. Quoted here, nothing else changed.
while pgrep -f "train_chat.py" > /dev/null; do sleep 20; done
for S in 1 2; do
  CHAT_DATA_DIR="$PWD/data/chat/prepared_mix_ctrl_honest" taskset -c 2,3 nice -n 19 ionice -c3 \
    .venv-gpu/bin/python3 -u lens/scripts/train_chat.py --d 1024 --window 32 --epochs 3 --batch 512 \
    --lr 0.4 --lr-decay 0.5 --lam-concept 0.3 --lam-act 0.0 --seed $S --device gpu --assistant-only \
    --train-turn-end --direct --direct-mode tied --max-windows 2000000 \
    --split-file "$PWD/data/chat/prepared_mix_ctrl_honest/split_matched_v1.npy" \
    --out d1024_s$S > logs/d1024/d1024_s$S.log 2>&1
  echo "d1024 s$S rc=$?"
done
echo "D1024-SEEDS COMPLETE"
