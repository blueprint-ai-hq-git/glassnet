#!/usr/bin/env bash
# INTERFACE-WIDTH DIAGNOSTIC: readable concepts + a low-rank direct path of rank r, to measure how much breadth each added interface
# scalar buys and what it costs in explanation. Predictions: lens/runs/INTERFACE-WIDTH-PREDICTIONS.txt
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
OUT=lens/runs/INTERFACE-WIDTH.txt
: > "$OUT"
export CHAT_DATA_DIR="$PWD/data/chat/prepared_mix_ctrl_honest"
export TC_CONCEPTS=chat_concepts_wide60
SPLIT="$PWD/data/chat/prepared_mix_ctrl_honest/split_matched_v1.npy"
if pgrep -x cs2 >/dev/null; then echo "SKIP: cs2 is running" | tee -a "$OUT"; exit 0; fi
for R in 8 32 128; do
  TAG="wide60_lam1.0_dir${R}_s0"
  echo "=== arm $TAG start $(date '+%H:%M')" | tee -a "$OUT"
  taskset -c 2,3 nice -n 19 ionice -c3 \
    .venv-gpu/bin/python3 -u lens/scripts/train_chat.py \
    --d 1024 --window 32 --epochs 18 --batch 512 --lr 0.4 --lr-decay 0.5 --lam-concept 1.0 --lam-act 0.0 \
    --seed 0 --device gpu --assistant-only --train-turn-end --max-windows 600000 --drop-unk --no-epoch-ckpts \
    --direct --direct-mode lowrank --direct-rank "$R" \
    --split-file "$SPLIT" --out "nodirect1024_$TAG" > "logs/exposure/nodirect1024_$TAG.log" 2>&1
  rc=$?
  if [ "$rc" -ne 0 ]; then
    echo "ARM FAILED $TAG rc=$rc" | tee -a "$OUT"; tail -8 "logs/exposure/nodirect1024_$TAG.log" | tee -a "$OUT"; exit 1
  fi
  grep -E "final VAL|-> [0-9]+/[0-9]+ pass" "logs/exposure/nodirect1024_$TAG.log" | tail -2 | tee -a "$OUT"
done
echo "=== breadth across interface widths (baseline and control for reference)" | tee -a "$OUT"
taskset -c 0,1 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/scripts/measure_activation_spread.py \
  nodirect1024_wide60_lam1.0_s0 nodirect1024_wide60_lam1.0_dir8_s0 nodirect1024_wide60_lam1.0_dir32_s0 \
  nodirect1024_wide60_lam1.0_dir128_s0 direct1024long_s0 2>&1 | tee -a "$OUT"
echo "=== explanation cost: concept share vs direct share ===" | tee -a "$OUT"
for T in nodirect1024_wide60_lam1.0_dir8_s0 nodirect1024_wide60_lam1.0_dir32_s0 nodirect1024_wide60_lam1.0_dir128_s0; do
  taskset -c 0,1 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/explain_verified.py \
    --ckpt "lens/runs/chat/${T}_best.npz" 2>&1 | grep -iE 'concept share|direct share|residual' | head -3 | tee -a "$OUT" || true
done
echo "INTERFACE-WIDTH COMPLETE" | tee -a "$OUT"
