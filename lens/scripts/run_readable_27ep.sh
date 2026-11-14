#!/usr/bin/env bash
# 27-epoch readable arm: is the vocabulary deficit CONVERGENCE or CAPACITY? Config-only, one change from the 18-epoch arm.
# Predictions: lens/runs/DIVERSITY-CONVERGENCE-PREDICTIONS.txt
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
OUT=lens/runs/DIVERSITY-CONVERGENCE.txt
: > "$OUT"
TAG=nodirect1024long27_s0
SPLIT="$PWD/data/chat/prepared_mix_ctrl_honest/split_matched_v1.npy"
export CHAT_DATA_DIR="$PWD/data/chat/prepared_mix_ctrl_honest"
if pgrep -x sober >/dev/null || pgrep -x RobloxPlayer >/dev/null || pgrep -x cs2 >/dev/null; then
  echo "SKIP: a game is running" | tee -a "$OUT"; exit 0
fi
taskset -c 2,3 nice -n 19 ionice -c3 \
  .venv-gpu/bin/python3 -u lens/scripts/train_chat.py \
  --d 1024 --window 32 --epochs 27 --batch 512 --lr 0.4 --lr-decay 0.5 --lam-concept 0.3 --lam-act 0.0 \
  --seed 0 --device gpu --assistant-only --train-turn-end --max-windows 600000 --drop-unk --no-epoch-ckpts \
  --split-file "$SPLIT" --out "$TAG" > "logs/exposure/$TAG.log" 2>&1
rc=$?
if [ "$rc" -ne 0 ]; then
  echo "ARM FAILED rc=$rc" | tee -a "$OUT"; tail -6 "logs/exposure/$TAG.log" | tee -a "$OUT"; echo "DIVERSITY-CONVERGENCE FAILED" | tee -a "$OUT"; exit 1
fi
grep -E "final VAL|-> [0-9]+/[0-9]+ pass" "logs/exposure/$TAG.log" | tail -3 | tee -a "$OUT"
echo "DIVERSITY-CONVERGENCE COMPLETE" | tee -a "$OUT"
