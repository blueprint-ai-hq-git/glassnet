#!/bin/bash
# SEED ARMS FOR THE MATCHED-9-EPOCH COMPARISON, WITH A DISK GUARD (2026-11-14 01:00)
#
# WHAT CHANGED FROM run_exposure_seeds.sh: a free-space check before every arm. On 2026-11-14 00:45 the machine rebooted and came back
# with only 8.5 GB free while lens/runs/chat holds 158 GB in 11,270 files. Each 9-epoch d1024 arm writes 1.6 GB of checkpoints, so two
# d1024 arms plus two d512 arms need about 4 GB. Without a guard a run that hits a full disk dies at a checkpoint write part-way through
# an epoch - so this refuses to start an arm it cannot afford, and records why instead of failing silently.
#
# WHY SEEDS. The matched 9-epoch comparison (all four endpoint rules agreeing: best-of-N +1.30, final +1.50, last-3 +1.71, all-epoch
# mean +2.85) is ONE run per side. A single seed is worth up to a point of luck on this recipe, which is the size of the effect.
#
# PREDICTION, WRITTEN BEFORE THE RUN:
#   P1  every seed-matched pair (1 vs 1, 2 vs 2) is positive under best-of-N, and the three-seed paired mean is at least +1.0;
#   P2  at least three of the four endpoint rules stay positive on the seed-averaged arms;
#   P3  both arms still peak in the epoch 5-7 region.
# FALSIFIER: any negative seed-matched pair under best-of-N, or a seed-averaged effect below +0.5, means the matched-training width claim
# is NOT established and the public document must say so.
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
export OPENBLAS_NUM_THREADS=2
mkdir -p logs/exposure
MIN_GB=5
free_gb() { df -BG . | awk 'NR==2 {gsub("G","",$4); print $4}'; }
wait_for_quiet() {
  while pgrep -x sober > /dev/null || pgrep -x RobloxPlayer > /dev/null || pgrep -x cs2 > /dev/null; do sleep 60; done
  while pgrep -f "train_chat.py" > /dev/null; do sleep 30; done
}
run_arm() {  # $1=d  $2=seed  $3=batch  $4=tag
  local need=2; [ "$1" = "512" ] && need=1
  local have; have=$(free_gb)
  if [ "$have" -lt "$MIN_GB" ]; then
    echo "SKIPPED $4: only ${have} GB free, guard needs ${MIN_GB} GB (an arm this size writes ~${need} GB of checkpoints)" | tee -a lens/runs/DISK-GUARD.log
    return 0
  fi
  echo "arm $4 starting with ${have} GB free"
  CHAT_DATA_DIR="$PWD/data/chat/prepared_mix_ctrl_honest" taskset -c 2,3 nice -n 19 ionice -c3 \
    .venv-gpu/bin/python3 -u lens/scripts/train_chat.py --d "$1" --window 32 --epochs 9 --batch "$3" \
    --lr 0.4 --lr-decay 0.5 --lam-concept 0.3 --lam-act 0.0 --seed "$2" --device gpu --assistant-only \
    --train-turn-end --direct --direct-mode tied --max-windows 2000000 \
    --split-file "$PWD/data/chat/prepared_mix_ctrl_honest/split_matched_v1.npy" \
    --out "$4" > "logs/exposure/$4.log" 2>&1
  echo "$4 rc=$?"
}
for S in 1 2; do wait_for_quiet; run_arm 1024 $S 512 "d1024_e9_s$S"; done
for S in 1 2; do wait_for_quiet; run_arm 512 $S 1024 "d512_e9_s$S"; done
echo "EXPOSURE-SEEDS-GUARDED COMPLETE"
