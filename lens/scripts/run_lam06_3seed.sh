#!/usr/bin/env bash
# LAM 0.6 SEED CHECK: seeds 1 and 2, so the lam 0.6 breadth/honesty claim rests on three paired seeds against lam 0.3.
# Predictions written BEFORE this ran: lens/runs/LAM06-3SEED-PREDICTIONS.txt
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
OUT=lens/runs/LAM06-3SEED.txt
: > "$OUT"
export CHAT_DATA_DIR="$PWD/data/chat/prepared_mix_ctrl_honest"
export TC_CONCEPTS=chat_concepts_wide60
SPLIT="$PWD/data/chat/prepared_mix_ctrl_honest/split_matched_v1.npy"
if pgrep -x cs2 >/dev/null; then echo "SKIP: cs2 is running" | tee -a "$OUT"; exit 0; fi
for SEED in 1 2; do
  TAG="wide60_lam0.6_s${SEED}"
  echo "=== arm $TAG start $(date '+%H:%M')" | tee -a "$OUT"
  taskset -c 2,3 nice -n 19 ionice -c3 \
    .venv-gpu/bin/python3 -u lens/scripts/train_chat.py \
    --d 1024 --window 32 --epochs 18 --batch 512 --lr 0.4 --lr-decay 0.5 --lam-concept 0.6 --lam-act 0.0 \
    --seed "$SEED" --device gpu --assistant-only --train-turn-end --max-windows 600000 --drop-unk --no-epoch-ckpts \
    --split-file "$SPLIT" --out "nodirect1024_$TAG" > "logs/exposure/nodirect1024_$TAG.log" 2>&1
  rc=$?
  if [ "$rc" -ne 0 ]; then
    echo "ARM FAILED $TAG rc=$rc" | tee -a "$OUT"; tail -6 "logs/exposure/nodirect1024_$TAG.log" | tee -a "$OUT"; exit 1
  fi
  grep -E "final VAL" "logs/exposure/nodirect1024_$TAG.log" | tail -1 | tee -a "$OUT"
done
echo "=== breadth and activation spread, all three lam 0.6 seeds plus the lam 0.3 baselines" | tee -a "$OUT"
taskset -c 0,1 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/scripts/measure_activation_spread.py \
  nodirect1024_wide60_lam0.6_s0 nodirect1024_wide60_lam0.6_s1 nodirect1024_wide60_lam0.6_s2 \
  nodirect1024wide60_s0 nodirect1024_wide60_s1 nodirect1024_wide60_s2 2>&1 | tee -a "$OUT"
echo "LAM06-3SEED COMPLETE" | tee -a "$OUT"
