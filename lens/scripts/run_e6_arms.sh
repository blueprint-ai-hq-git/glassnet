#!/bin/bash
# THE 6-EPOCH CONFIGURATION: the cheapest training length that captures both peaks (2026-11-14 00:45)
#
# WHY 6. Both arms of the exposure test peak at epoch 6 and then drift around a plateau:
#   d1024 @9: 24.46 28.18 28.85 28.95 28.67 [29.81] 29.16 29.20 29.17   <- best at epoch 6
#   d512  @9: 19.58 24.18 25.13 25.01 25.99 [28.51] 27.07 27.65 27.67   <- best at epoch 6
# So three epochs past the peak buys nothing on either arm, and the 9-epoch runs cost 50% more compute for a number that is equal or
# slightly worse. If a 6-epoch schedule (lr 0.4 -> 0.2 over 6 epochs instead of 9) reproduces both peaks, that becomes the shipped
# configuration for the 50M line and every future arm is a third cheaper.
#
# THE NUMBER THIS MUST MATCH, from the matched 9-epoch comparison (tools/compare_arms.py, all four rules agreed):
#   best-of-N +1.30 | final +1.50 | last-3 +1.71 | all-epoch mean +2.85   for width at matched training
#
# PREDICTION, WRITTEN BEFORE THE RUN:
#   P1  d1024 at 6 epochs reaches at least 29.3 (its 9-epoch peak was 29.81 and its epoch-6 value was 29.81, so a properly scaled
#       6-epoch schedule should land at or near the peak rather than past it);
#   P2  d512 at 6 epochs reaches at least 28.0 (its 9-epoch epoch-6 value was 28.51);
#   P3  the width gap at 6 epochs is positive under best-of-N and between +0.8 and +3.0 - i.e. the same effect as at 9 epochs, at two
#       thirds of the cost.
# FALSIFIER: if the gap at 6 epochs is negative, or either arm lands more than 1.5 points below its 9-epoch epoch-6 value, then the
# 6-epoch configuration does NOT reproduce the peaks and the 9-epoch runs stay the reference.
#
# Cost: d512 ~17 min, d1024 ~35 min. Waits for any game and for the seed arms to finish, so it never competes for the machine.
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
export OPENBLAS_NUM_THREADS=2
mkdir -p logs/e6
while pgrep -x sober > /dev/null || pgrep -x RobloxPlayer > /dev/null || pgrep -x cs2 > /dev/null; do sleep 60; done
while pgrep -f "train_chat.py" > /dev/null; do sleep 30; done
CHAT_DATA_DIR="$PWD/data/chat/prepared_mix_ctrl_honest" taskset -c 2,3 nice -n 19 ionice -c3 \
  .venv-gpu/bin/python3 -u lens/scripts/train_chat.py --d 512 --window 32 --epochs 6 --batch 1024 \
  --lr 0.4 --lr-decay 0.5 --lam-concept 0.3 --lam-act 0.0 --seed 0 --device gpu --assistant-only \
  --train-turn-end --direct --direct-mode tied --max-windows 2000000 \
  --split-file "$PWD/data/chat/prepared_mix_ctrl_honest/split_matched_v1.npy" \
  --out e6_d512_s0 > logs/e6/d512_e6_s0.log 2>&1
echo "e6 d512 rc=$?"
CHAT_DATA_DIR="$PWD/data/chat/prepared_mix_ctrl_honest" taskset -c 2,3 nice -n 19 ionice -c3 \
  .venv-gpu/bin/python3 -u lens/scripts/train_chat.py --d 1024 --window 32 --epochs 6 --batch 512 \
  --lr 0.4 --lr-decay 0.5 --lam-concept 0.3 --lam-act 0.0 --seed 0 --device gpu --assistant-only \
  --train-turn-end --direct --direct-mode tied --max-windows 2000000 \
  --split-file "$PWD/data/chat/prepared_mix_ctrl_honest/split_matched_v1.npy" \
  --out e6_d1024_s0 > logs/e6/d1024_e6_s0.log 2>&1
echo "e6 d1024 rc=$?"
echo "E6 COMPLETE"
