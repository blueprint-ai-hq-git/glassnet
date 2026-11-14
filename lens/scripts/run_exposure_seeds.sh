#!/bin/bash
# SEEDS FOR THE MATCHED-9-EPOCH COMPARISON (2026-11-14 00:20)
#
# WHAT IS MEASURED. At 9 epochs with matched schedules and one seed per side (seed 0):
#   d1024 best 29.81 / final 29.17 / last-3 29.18 / mean 28.49
#   d512  best 28.51 / final 27.67 / last-3 27.47 / mean 25.64
#   width  +1.30 / +1.50 / +1.71 / +2.85 - ALL FOUR RULES AGREE IN SIGN (tools/compare_arms.py).
# That is the first comparison in this line where the endpoint rule does not decide the answer, and it is also the comparison that
# corrected the earlier +3.86: most of that gap was training length, not parameters.
#
# WHY SEEDS. The matched comparison is ONE run per side. The 3-epoch line already showed a single seed is worth up to 1 point of luck
# (d1024 28.51 to 29.45 across seeds), which is the same size as the effect being claimed here. One seed cannot carry a 1.3-point claim.
#
# ARMS: d1024 seed 1, d1024 seed 2, d512 seed 1, d512 seed 2, all at 9 epochs, matched schedules, same data.
#
# PREDICTION, WRITTEN BEFORE THE RUN:
#   P1  every seed-matched pair (1 vs 1, 2 vs 2) is positive under best-of-N, and the three-seed paired mean is at least +1.0;
#   P2  at least three of the four endpoint rules stay positive on the seed-averaged arms - i.e. the sign does not depend on the rule,
#       as it did not for seed 0;
#   P3  both arms still peak in the region of epoch 5-7 (the seed-0 curves peaked at 6), so a 6-epoch configuration remains the cheap
#       one to ship.
# FALSIFIER: if any seed-matched pair is negative under best-of-N, or the seed-averaged effect falls below +0.5, the matched-training
# width claim is NOT established and the public document must say so.
#
# WAITS FOR THE GAME. Yahya plays Roblox on this machine (it runs on CPU, GlassNet is allowed the GPU), but the standing rule is no new
# heavy work while a game is running, so this waits for sober/RobloxPlayer/cs2 to exit before starting, and re-checks between arms.
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
export OPENBLAS_NUM_THREADS=2
mkdir -p logs/exposure
wait_for_quiet() {
  while pgrep -x sober > /dev/null || pgrep -x RobloxPlayer > /dev/null || pgrep -x cs2 > /dev/null; do sleep 60; done
  while pgrep -f "train_chat.py" > /dev/null; do sleep 30; done
}
wait_for_quiet
echo "machine quiet at $(date '+%F %T'), starting"
for S in 1 2; do
  wait_for_quiet
  CHAT_DATA_DIR="$PWD/data/chat/prepared_mix_ctrl_honest" taskset -c 2,3 nice -n 19 ionice -c3 \
    .venv-gpu/bin/python3 -u lens/scripts/train_chat.py --d 1024 --window 32 --epochs 9 --batch 512 \
    --lr 0.4 --lr-decay 0.5 --lam-concept 0.3 --lam-act 0.0 --seed $S --device gpu --assistant-only \
    --train-turn-end --direct --direct-mode tied --max-windows 2000000 \
    --split-file "$PWD/data/chat/prepared_mix_ctrl_honest/split_matched_v1.npy" \
    --out exposure_d1024_e9_s$S > logs/exposure/d1024_e9_s$S.log 2>&1
  echo "d1024 e9 s$S rc=$?"
done
for S in 1 2; do
  wait_for_quiet
  CHAT_DATA_DIR="$PWD/data/chat/prepared_mix_ctrl_honest" taskset -c 2,3 nice -n 19 ionice -c3 \
    .venv-gpu/bin/python3 -u lens/scripts/train_chat.py --d 512 --window 32 --epochs 9 --batch 1024 \
    --lr 0.4 --lr-decay 0.5 --lam-concept 0.3 --lam-act 0.0 --seed $S --device gpu --assistant-only \
    --train-turn-end --direct --direct-mode tied --max-windows 2000000 \
    --split-file "$PWD/data/chat/prepared_mix_ctrl_honest/split_matched_v1.npy" \
    --out exposure_d512_e9_s$S > logs/exposure/d512_e9_s$S.log 2>&1
  echo "d512 e9 s$S rc=$?"
done
echo "EXPOSURE-SEEDS COMPLETE"
