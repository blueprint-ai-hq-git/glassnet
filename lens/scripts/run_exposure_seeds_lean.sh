#!/bin/bash
# REMAINING SEED ARMS, CHECKPOINT-LEAN (2026-11-14 02:45)
#
# WHY THIS REPLACES run_exposure_seeds_guarded.sh PART-WAY THROUGH. Disk fell to 7 GB with 3 arms left. With the old behaviour each
# 9-epoch d1024 arm writes 11 checkpoints (~1.6 GB); the next d1024 arm would trip the 5 GB guard and be skipped. But the per-epoch
# CURVE does not need weight files - history.jsonl records every epoch's metrics independently - so --no-epoch-ckpts keeps every number
# this experiment reports while writing only the best and final checkpoints (~0.36 GB per d1024 arm instead of 1.6 GB).
#
# WHAT IS ALREADY MEASURED AND MUST NOT CHANGE: seed 0 d1024 9-epoch best 29.81; seed 1 (finishing now) is at 29.78 by epoch 8. The
# comparison this completes is the matched 9-epoch one, whose seed-0 result was +1.30 (best-of-N) with all four endpoint rules agreeing.
#
# ARMS: d1024 seed 2, then d512 seeds 1 and 2, all 9 epochs, matched schedules, --no-epoch-ckpts.
#
# PREDICTION, WRITTEN BEFORE THE RUN:
#   P1  every seed-matched pair at 9 epochs is positive under best-of-N, and the paired mean over seeds 0-2 is at least +1.0;
#   P2  the fewer-checkpoints flag changes no number: history.jsonl still records all 9 epochs per arm, and the shapes of the curves
#       match the arms that kept their checkpoints (d1024 seed 0 peaked at epoch 6, d512 seed 0 peaked at epoch 6);
#   P3  the disk stays above 5 GB for all three arms.
# FALSIFIER: if any paired difference is negative, or the paired mean is below +0.5, the matched-training width claim is NOT established
# and the public document must be corrected again.
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
export OPENBLAS_NUM_THREADS=2
MIN_GB=4
free_gb() { df -BG . | awk 'NR==2 {gsub("G","",$4); print $4}'; }
wait_for_quiet() {
  while pgrep -x sober > /dev/null || pgrep -x RobloxPlayer > /dev/null || pgrep -x cs2 > /dev/null; do sleep 60; done
  while pgrep -f "train_chat.py" > /dev/null; do sleep 30; done
}
run_arm() {
  local have; have=$(free_gb)
  if [ "$have" -lt "$MIN_GB" ]; then
    echo "SKIPPED $4: only ${have} GB free (guard ${MIN_GB} GB)" | tee -a lens/runs/DISK-GUARD.log
    return 0
  fi
  echo "arm $4 starting with ${have} GB free"
  CHAT_DATA_DIR="$PWD/data/chat/prepared_mix_ctrl_honest" taskset -c 2,3 nice -n 19 ionice -c3 \
    .venv-gpu/bin/python3 -u lens/scripts/train_chat.py --d "$1" --window 32 --epochs 9 --batch "$3" \
    --lr 0.4 --lr-decay 0.5 --lam-concept 0.3 --lam-act 0.0 --seed "$2" --device gpu --assistant-only \
    --train-turn-end --direct --direct-mode tied --max-windows 2000000 --no-epoch-ckpts \
    --split-file "$PWD/data/chat/prepared_mix_ctrl_honest/split_matched_v1.npy" \
    --out "$4" > "logs/exposure/$4.log" 2>&1
  echo "$4 rc=$? free=$(free_gb)GB"
}
wait_for_quiet
run_arm 1024 2 512 "d1024_e9_s2"
wait_for_quiet
run_arm 512 1 1024 "d512_e9_s1"
wait_for_quiet
run_arm 512 2 1024 "d512_e9_s2"
echo "EXPOSURE-SEEDS-LEAN COMPLETE"
