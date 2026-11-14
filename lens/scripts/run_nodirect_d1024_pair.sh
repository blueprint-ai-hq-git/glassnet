#!/usr/bin/env bash
# d1024 readable-vs-control pair. Same protocol as run_nodirect_9ep.sh. Predictions: lens/runs/NODIRECT-D1024-PREDICTIONS.txt
# QUEUED, not launched: d1024 costs roughly twice d512 per epoch, so this deserves a fresh game check before it takes the GPU.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
OUT=lens/runs/NODIRECT-D1024.txt
: > "$OUT"
SPLIT="$PWD/data/chat/prepared_mix_ctrl_honest/split_matched_v1.npy"
COMMON=(--d 1024 --window 32 --epochs 9 --batch 512 --lr 0.4 --lr-decay 0.5 --lam-concept 0.3 --lam-act 0.0
        --seed 0 --device gpu --assistant-only --train-turn-end --max-windows 600000 --drop-unk --no-epoch-ckpts
        --split-file "$SPLIT")
export CHAT_DATA_DIR="$PWD/data/chat/prepared_mix_ctrl_honest"
run_arm () {
  local TAG="$1"; shift
  if pgrep -x sober >/dev/null || pgrep -x RobloxPlayer >/dev/null || pgrep -x cs2 >/dev/null; then
    echo "SKIP $TAG: a game is running" | tee -a "$OUT"; return 0
  fi
  echo "=== $TAG ===" | tee -a "$OUT"
  taskset -c 2,3 nice -n 19 ionice -c3 \
    .venv-gpu/bin/python3 -u lens/scripts/train_chat.py "${COMMON[@]}" "$@" --out "$TAG" > "logs/exposure/$TAG.log" 2>&1
  local rc=$?
  if [ "$rc" -ne 0 ]; then
    echo "ARM FAILED rc=$rc ($TAG)" | tee -a "$OUT"; tail -6 "logs/exposure/$TAG.log" | tee -a "$OUT"; return 1
  fi
  grep -E "final VAL|-> [0-9]+/[0-9]+ pass" "logs/exposure/$TAG.log" | tail -3 | tee -a "$OUT"
  return 0
}
run_arm nodirect1024_d512_s0 || { echo "NODIRECT-D1024 FAILED" | tee -a "$OUT"; exit 1; }
run_arm direct1024_d512_s0 --direct --direct-mode tied || { echo "NODIRECT-D1024 FAILED" | tee -a "$OUT"; exit 1; }
echo "NODIRECT-D1024 COMPLETE" | tee -a "$OUT"
