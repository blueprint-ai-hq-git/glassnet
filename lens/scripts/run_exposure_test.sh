#!/bin/bash
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"   # resolved from this file, no machine path
# THE EXPOSURE TEST: does the reference catch up with more training? (2026-11-13 22:00)
#
# WHERE WE ARE. d1024 (47,468,238 params) reaches 29.11 mean over 3 seeds by position at 3 epochs; the d512 reference (15,567,566) reaches
# 25.16 mean over 3 seeds. Paired on seed that is +3.88 (seed 0 +3.86, seed 1 +3.91, seed 2 +4.08). Both arms saw the SAME data:
# 2,000,000 windows x 32 tokens x 3 epochs = 192M tokens. So the comparison is at EQUAL DATA, which is the practical question.
#
# WHAT THE RUNNING 7-EPOCH ARM ALREADY SHOWED, AND WHY IT IS CONFOUNDED. It is at epoch 4 with 24.41 / 28.13 / 28.86 / 29.18 -
# note epoch 3 (28.86) is BELOW the 3-epoch run's epoch-3 29.38. That is not the model getting worse; `--epochs 7` stretches the same
# linear learning-rate decay (0.4 -> 0.2) over 7 epochs instead of 3, so at any given epoch its learning rate is higher and its
# trajectory is different. Comparing epoch N across different --epochs values compares two different schedules. Recorded before the
# 7-epoch result lands, because it changes what that result can mean: a gain at epoch 7 would be "more epochs at a stretched schedule",
# not "more data helps".
#
# THE QUESTION THIS ARM ANSWERS, which is the one that could actually overturn the width claim: the d512 REFERENCE may simply be
# less trained. If d512 improves steeply with more epochs, it can catch d1024 and the +3.88 is an artefact of unequal training.
#
# ARMS, same schedule shape for both (linear decay 0.4 -> 0.2 over 9 epochs, so the schedules match each other):
#   A: d512 seed 0, 9 epochs   (~12 min/epoch, ~1.8 h)  - does the reference catch up?
#   B: d1024 seed 0, 9 epochs  (~30 min/epoch, ~4.5 h)  - does the wide model keep gaining?
#
# PREDICTIONS, WRITTEN BEFORE THE RUN:
#   A1  d512 at 9 epochs improves on its 3-epoch 25.52, but stays BELOW d1024's 3-epoch 29.38. Falsifier: if d512 @9 epochs reaches
#       29.38 or higher, the reference catches the wide model with 1/3 the parameters and the width claim in docs/D1024-BEATS-D512.md
#       must be withdrawn.
#   A2  the gain is sublinear: d512's 9-epoch value is less than 3x the 3-epoch gain over its own first epoch, i.e. it does not
#       simply keep climbing at the 3-epoch rate.
#   B1  d1024 at 9 epochs beats its own 3-epoch 29.38 by at least 1.0 point. Falsifier: no gain means this width has saturated at this
#       data and extra epochs are wasted compute for the 50M line.
#   B2  the gap between the arms at matched schedule (both 9 epochs) is smaller than at 3 epochs (+3.86), because the reference is the
#       less-trained side. If instead the gap WIDENS, width compounds with training and the case for the 50M model is stronger.
#
# Cost ~6.3 h total, one checkpoint per epoch per arm, resumed by nothing (each arm writes its own log and output name). Stop the unit
# at any time with: systemctl --user stop glassnet-exposure
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
export OPENBLAS_NUM_THREADS=2
mkdir -p logs/exposure
while pgrep -f "train_chat.py" > /dev/null; do sleep 30; done
CHAT_DATA_DIR="$PWD/data/chat/prepared_mix_ctrl_honest" taskset -c 2,3 nice -n 19 ionice -c3 \
  .venv-gpu/bin/python3 -u lens/scripts/train_chat.py --d 512 --window 32 --epochs 9 --batch 1024 \
  --lr 0.4 --lr-decay 0.5 --lam-concept 0.3 --lam-act 0.0 --seed 0 --device gpu --assistant-only \
  --train-turn-end --direct --direct-mode tied --max-windows 2000000 \
  --split-file "$PWD/data/chat/prepared_mix_ctrl_honest/split_matched_v1.npy" \
  --out exposure_d512_e9_s0 > logs/exposure/d512_e9_s0.log 2>&1
echo "d512 e9 rc=$?"
CHAT_DATA_DIR="$PWD/data/chat/prepared_mix_ctrl_honest" taskset -c 2,3 nice -n 19 ionice -c3 \
  .venv-gpu/bin/python3 -u lens/scripts/train_chat.py --d 1024 --window 32 --epochs 9 --batch 512 \
  --lr 0.4 --lr-decay 0.5 --lam-concept 0.3 --lam-act 0.0 --seed 0 --device gpu --assistant-only \
  --train-turn-end --direct --direct-mode tied --max-windows 2000000 \
  --split-file "$PWD/data/chat/prepared_mix_ctrl_honest/split_matched_v1.npy" \
  --out exposure_d1024_e9_s0 > logs/exposure/d1024_e9_s0.log 2>&1
echo "d1024 e9 rc=$?"
echo "EXPOSURE COMPLETE"
