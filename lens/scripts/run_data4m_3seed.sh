#!/usr/bin/env bash
# 4M SEED CHECK: the best configuration measured today, at seeds 1 and 2, with generation measured through the REAL forward.
# Predictions BEFORE the run: lens/runs/DATA4M-3SEED-PREDICTIONS.txt
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
OUT=lens/runs/DATA4M-3SEED.txt
: > "$OUT"
export CHAT_DATA_DIR="$PWD/data/chat/prepared_mix_ctrl_honest"
export TC_CONCEPTS=chat_concepts_wide60
SPLIT="$PWD/data/chat/prepared_mix_ctrl_honest/split_matched_v1.npy"
if pgrep -x cs2 >/dev/null; then echo "SKIP: cs2 is running" | tee -a "$OUT"; exit 0; fi
G="env -u PYTHONPATH -u PYTHONHOME taskset -c 0,1 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/chat_generate_real.py"
for SEED in 1 2; do
  TAG="wide60_lam1.0_data4m_e12_s${SEED}"
  echo "=== arm $TAG start $(date '+%H:%M')" | tee -a "$OUT"
  taskset -c 2,3 nice -n 19 ionice -c3 \
    .venv-gpu/bin/python3 -u lens/scripts/train_chat.py \
    --d 1024 --window 32 --epochs 12 --batch 512 --lr 0.4 --lr-decay 0.5 --lam-concept 1.0 --lam-act 0.0 \
    --seed "$SEED" --device gpu --assistant-only --train-turn-end --max-windows 4000000 --drop-unk --no-epoch-ckpts \
    --split-file "$SPLIT" --out "nodirect1024_$TAG" > "logs/exposure/nodirect1024_$TAG.log" 2>&1
  rc=$?
  if [ "$rc" -ne 0 ]; then
    echo "ARM FAILED $TAG rc=$rc" | tee -a "$OUT"; tail -6 "logs/exposure/nodirect1024_$TAG.log" | tee -a "$OUT"
    echo "DATA4M-3SEED FAILED" | tee -a "$OUT"; exit 1
  fi
  grep -E "final VAL" "logs/exposure/nodirect1024_$TAG.log" | tail -1 | tee -a "$OUT"
  $G --ckpt "lens/runs/chat/nodirect1024_${TAG}_best.npz" --prompts 24 --gen 24 --mode greedy 2>&1 | grep -vE '^cached:|^   G: ' | tee -a "$OUT"
  rcg=${PIPESTATUS[0]}
  if [ "$rcg" -ne 0 ]; then echo "MEASUREMENT FAILED $TAG rc=$rcg" | tee -a "$OUT"; echo "DATA4M-3SEED FAILED" | tee -a "$OUT"; exit 1; fi
done
echo "DATA4M-3SEED COMPLETE" | tee -a "$OUT"
