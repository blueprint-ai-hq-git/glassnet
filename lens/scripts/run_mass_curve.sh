#!/usr/bin/env bash
# MASS-vs-ACCURACY CURVE: ONE mechanism (row-content supervision), THREE weights, same 6-epoch budget. Predictions before the run:
# lens/runs/MASS-CURVE-PREDICTIONS.txt
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
OUT=lens/runs/MASS-CURVE.txt
: > "$OUT"
export CHAT_DATA_DIR="$PWD/data/chat/prepared_mix_ctrl_honest"
export TC_CONCEPTS=chat_concepts_wide60
SPLIT="$PWD/data/chat/prepared_mix_ctrl_honest/split_matched_v1.npy"
fail=0
for W in 2.0 8.0 30.0; do
  if pgrep -x cs2 >/dev/null; then echo "SKIP weight $W: cs2 running" | tee -a "$OUT"; continue; fi
  TAG="masscurve_w${W}_data4m_e6_s0"
  echo "=== $TAG start $(date '+%H:%M')" | tee -a "$OUT"
  taskset -c 6,7 nice -n 19 ionice -c3 \
    .venv-gpu/bin/python3 -u lens/scripts/train_chat.py \
    --d 1024 --window 32 --epochs 6 --batch 512 --lr 0.4 --lr-decay 0.5 --lam-concept 1.0 --lam-act 0.0 \
    --lam-answer-content "$W" \
    --seed 0 --device gpu --assistant-only --train-turn-end --max-windows 4000000 --drop-unk --no-epoch-ckpts \
    --split-file "$SPLIT" --out "nodirect1024_$TAG" > "logs/exposure/nodirect1024_$TAG.log" 2>&1
  rc=$?
  if [ "$rc" -ne 0 ]; then echo "WEIGHT $W FAILED rc=$rc" | tee -a "$OUT"; tail -6 "logs/exposure/nodirect1024_$TAG.log" | tee -a "$OUT"; fail=1; continue; fi
  grep -E 'ep 6/6' "logs/exposure/nodirect1024_$TAG.log" | sed 's/   MASKED.*//' | tee -a "$OUT"
  env -u PYTHONPATH -u PYTHONHOME taskset -c 0,1 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/input_vs_output.py \
    --ckpt "lens/runs/chat/nodirect1024_${TAG}_best.npz" 2>&1 | grep -E 'M1:|M2:' | tee -a "$OUT"
done
echo "=== curve summary (weight | M1 mass | VAL) ===" | tee -a "$OUT"
grep -E 'M1:|ep 6/6' "$OUT" | sed 's/  */ /g' | tee -a "$OUT"
if [ "$fail" -ne 0 ]; then echo "MASS-CURVE FAILED" | tee -a "$OUT"; exit 1; fi
echo "MASS-CURVE COMPLETE" | tee -a "$OUT"
