#!/usr/bin/env bash
# NO-DIRECT ARM: can the model answer through the concept vector alone?
# Config change on the working trainer (omit --direct / --direct-mode), everything else copied verbatim from the reference
# invocation in run_dropunk_d1024.sh. Predictions: lens/runs/NODIRECT-PREDICTIONS.txt
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
OUT=lens/runs/NODIRECT-ARM.txt
: > "$OUT"
TAG=nodirect_d512_s0
if pgrep -x sober >/dev/null || pgrep -x RobloxPlayer >/dev/null || pgrep -x cs2 >/dev/null; then
  echo "SKIP: a game is running, not starting" | tee -a "$OUT"; exit 0
fi
echo "=== no-direct arm: $TAG ===" | tee -a "$OUT"
CHAT_DATA_DIR="$PWD/data/chat/prepared_mix_ctrl_honest" taskset -c 2,3 nice -n 19 ionice -c3 \
  .venv-gpu/bin/python3 -u lens/scripts/train_chat.py --d 512 --window 32 --epochs 3 --batch 512 \
  --lr 0.4 --lr-decay 0.5 --lam-concept 0.3 --lam-act 0.0 --seed 0 --device gpu --assistant-only \
  --train-turn-end --max-windows 600000 --drop-unk --no-epoch-ckpts \
  --split-file "$PWD/data/chat/prepared_mix_ctrl_honest/split_matched_v1.npy" \
  --out "$TAG" > "logs/exposure/$TAG.log" 2>&1
rc=$?
if [ "$rc" -ne 0 ]; then
  echo "ARM FAILED rc=$rc" | tee -a "$OUT"
  tail -6 "logs/exposure/$TAG.log" | tee -a "$OUT"
  echo "NODIRECT-ARM FAILED" | tee -a "$OUT"
  exit 1
fi
grep -E "final VAL|-> [0-9]+/[0-9]+ pass|NEW BEST" "logs/exposure/$TAG.log" | tail -4 | tee -a "$OUT"
echo "NODIRECT-ARM COMPLETE" | tee -a "$OUT"
