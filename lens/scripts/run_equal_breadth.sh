#!/usr/bin/env bash
# EQUAL-BREADTH ARMS: lam-concept 1.5 and 2.0, pushing the readable model's breadth toward the direct-path control's 539 tokens so the
# fair comparison (equal breadth, then accuracy) becomes possible. Predictions: lens/runs/EQUAL-BREADTH-PREDICTIONS.txt
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
OUT=lens/runs/EQUAL-BREADTH.txt
: > "$OUT"
export CHAT_DATA_DIR="$PWD/data/chat/prepared_mix_ctrl_honest"
export TC_CONCEPTS=chat_concepts_wide60
SPLIT="$PWD/data/chat/prepared_mix_ctrl_honest/split_matched_v1.npy"
if pgrep -x cs2 >/dev/null; then echo "SKIP: cs2 is running" | tee -a "$OUT"; exit 0; fi
for LAM in 1.5 2.0; do
  TAG="wide60_lam${LAM}_s0"
  echo "=== arm $TAG start $(date '+%H:%M')" | tee -a "$OUT"
  taskset -c 2,3 nice -n 19 ionice -c3 \
    .venv-gpu/bin/python3 -u lens/scripts/train_chat.py \
    --d 1024 --window 32 --epochs 18 --batch 512 --lr 0.4 --lr-decay 0.5 --lam-concept "$LAM" --lam-act 0.0 \
    --seed 0 --device gpu --assistant-only --train-turn-end --max-windows 600000 --drop-unk --no-epoch-ckpts \
    --split-file "$SPLIT" --out "nodirect1024_$TAG" > "logs/exposure/nodirect1024_$TAG.log" 2>&1
  rc=$?
  if [ "$rc" -ne 0 ]; then
    echo "ARM FAILED $TAG rc=$rc" | tee -a "$OUT"; tail -6 "logs/exposure/nodirect1024_$TAG.log" | tee -a "$OUT"; exit 1
  fi
  grep -E "concepts: [0-9]+ kept|final VAL|-> [0-9]+/[0-9]+ pass" "logs/exposure/nodirect1024_$TAG.log" | tail -3 | tee -a "$OUT"
done
echo "=== the full breadth-vs-accuracy curve, one instrument ===" | tee -a "$OUT"
taskset -c 0,1 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/scripts/measure_activation_spread.py \
  direct1024long_s0 nodirect1024wide60_s0 nodirect1024_wide60_lam0.6_s0 nodirect1024_wide60_lam1.0_s0 \
  nodirect1024_wide60_lam1.5_s0 nodirect1024_wide60_lam2.0_s0 2>&1 | tee -a "$OUT"
echo "EQUAL-BREADTH COMPLETE" | tee -a "$OUT"
