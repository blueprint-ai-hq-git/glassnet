#!/usr/bin/env bash
# EPOCH SWEEP: 12 and 9 epochs at the more-data recipe, to test whether the accuracy/generation trade is driven by training length
# (confidence). Predictions written BEFORE this ran: lens/runs/EPOCH-SWEEP-PREDICTIONS.txt
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
OUT=lens/runs/EPOCH-SWEEP.txt
: > "$OUT"
export CHAT_DATA_DIR="$PWD/data/chat/prepared_mix_ctrl_honest"
export TC_CONCEPTS=chat_concepts_wide60
SPLIT="$PWD/data/chat/prepared_mix_ctrl_honest/split_matched_v1.npy"
if pgrep -x cs2 >/dev/null; then echo "SKIP: cs2 is running" | tee -a "$OUT"; exit 0; fi
G="env -u PYTHONPATH -u PYTHONHOME taskset -c 0,1 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/chat_generate_compare.py"
for EP in 12 9; do
  TAG="wide60_lam1.0_data2m_e${EP}_s0"
  echo "=== arm $TAG start $(date '+%H:%M')" | tee -a "$OUT"
  taskset -c 2,3 nice -n 19 ionice -c3 \
    .venv-gpu/bin/python3 -u lens/scripts/train_chat.py \
    --d 1024 --window 32 --epochs "$EP" --batch 512 --lr 0.4 --lr-decay 0.5 --lam-concept 1.0 --lam-act 0.0 \
    --seed 0 --device gpu --assistant-only --train-turn-end --max-windows 2000000 --drop-unk --no-epoch-ckpts \
    --split-file "$SPLIT" --out "nodirect1024_$TAG" > "logs/exposure/nodirect1024_$TAG.log" 2>&1
  rc=$?
  if [ "$rc" -ne 0 ]; then
    echo "ARM FAILED $TAG rc=$rc" | tee -a "$OUT"; tail -6 "logs/exposure/nodirect1024_$TAG.log" | tee -a "$OUT"
    echo "EPOCH-SWEEP FAILED" | tee -a "$OUT"; exit 1
  fi
  grep -E "final VAL" "logs/exposure/nodirect1024_$TAG.log" | tail -1 | tee -a "$OUT"
  CK="lens/runs/chat/nodirect1024_${TAG}_best.npz"
  $G --ckpt "$CK" --prompts 24 --gen 24 --mode greedy 2>&1 | grep -vE '^cached:|^   [PG]: ' | tee -a "$OUT"
  rcg=${PIPESTATUS[0]}
  if [ "$rcg" -ne 0 ]; then echo "MEASUREMENT FAILED $TAG rc=$rcg" | tee -a "$OUT"; echo "EPOCH-SWEEP FAILED" | tee -a "$OUT"; exit 1; fi
done
echo "EPOCH-SWEEP COMPLETE" | tee -a "$OUT"
