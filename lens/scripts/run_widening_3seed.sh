#!/usr/bin/env bash
# PAIRED 3-SEED CHECK of the widening arm: seeds 1 and 2, each as (36-concept baseline, 53-concept widened).
# Seed 0 already exists from the two earlier runs, so this produces three paired seeds.
# Predictions written BEFORE this ran: lens/runs/WIDENING-3SEED-PREDICTIONS.txt
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
OUT=lens/runs/WIDENING-3SEED.txt
: > "$OUT"
export CHAT_DATA_DIR="$PWD/data/chat/prepared_mix_ctrl_honest"
SPLIT="$PWD/data/chat/prepared_mix_ctrl_honest/split_matched_v1.npy"
if pgrep -x sober >/dev/null || pgrep -x RobloxPlayer >/dev/null || pgrep -x cs2 >/dev/null; then
  echo "SKIP: a game is running" | tee -a "$OUT"; exit 0
fi
for SEED in 1 2; do
  for ARM in base wide; do
    if [ "$ARM" = "wide" ]; then
      TAG="wide60_s${SEED}"; export TC_CONCEPTS=chat_concepts_wide60
    else
      TAG="base36_s${SEED}"; unset TC_CONCEPTS
    fi
    echo "=== arm $TAG start $(date '+%H:%M')" | tee -a "$OUT"
    taskset -c 2,3 nice -n 19 ionice -c3 \
      .venv-gpu/bin/python3 -u lens/scripts/train_chat.py \
      --d 1024 --window 32 --epochs 18 --batch 512 --lr 0.4 --lr-decay 0.5 --lam-concept 0.3 --lam-act 0.0 \
      --seed "$SEED" --device gpu --assistant-only --train-turn-end --max-windows 600000 --drop-unk --no-epoch-ckpts \
      --split-file "$SPLIT" --out "nodirect1024_$TAG" > "logs/exposure/nodirect1024_$TAG.log" 2>&1
    rc=$?
    if [ "$rc" -ne 0 ]; then
      echo "ARM FAILED $TAG rc=$rc" | tee -a "$OUT"; tail -6 "logs/exposure/nodirect1024_$TAG.log" | tee -a "$OUT"; exit 1
    fi
    grep -E "concepts: [0-9]+ kept|final VAL" "logs/exposure/nodirect1024_$TAG.log" | tail -2 | tee -a "$OUT"
  done
done
echo "WIDENING-3SEED COMPLETE" | tee -a "$OUT"
