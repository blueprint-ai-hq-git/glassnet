#!/usr/bin/env bash
# lam 0 seeds 1 and 2: the 3-seed check the concept-cost finding requires. Predictions: lens/runs/LAM0-3SEED-PREDICTIONS.txt
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
OUT=lens/runs/LAM0-3SEED.txt
: > "$OUT"
export CHAT_DATA_DIR="$PWD/data/chat/prepared_mix_ctrl_honest"
export TC_CONCEPTS=chat_concepts_wide60
SPLIT="$PWD/data/chat/prepared_mix_ctrl_honest/split_matched_v1.npy"
fail=0
for SEED in 1 2; do
  if pgrep -x cs2 >/dev/null; then echo "SKIP seed $SEED: cs2 running" | tee -a "$OUT"; continue; fi
  TAG="lam0_data4m_e12_s${SEED}"
  echo "=== $TAG start $(date '+%H:%M') ===" | tee -a "$OUT"
  taskset -c 6,7 nice -n 19 ionice -c3 \
    .venv-gpu/bin/python3 -u lens/scripts/train_chat.py \
    --d 1024 --window 32 --epochs 12 --batch 512 --lr 0.4 --lr-decay 0.5 --lam-concept 0.0 --lam-act 0.0 \
    --concept-target next \
    --seed "$SEED" --device gpu --assistant-only --train-turn-end --max-windows 4000000 --drop-unk --no-epoch-ckpts \
    --split-file "$SPLIT" --out "nodirect1024_$TAG" > "logs/exposure/nodirect1024_$TAG.log" 2>&1
  rc=$?
  if [ "$rc" -ne 0 ]; then echo "SEED $SEED FAILED rc=$rc" | tee -a "$OUT"; tail -6 "logs/exposure/nodirect1024_$TAG.log" | tee -a "$OUT"; fail=1; continue; fi
  LINE=$(grep -E 'ep 12/12' "logs/exposure/nodirect1024_$TAG.log" | sed 's/   MASKED.*//')
  echo "$LINE" | tee -a "$OUT"
  [ -z "$LINE" ] && { echo "MISSING ENDPOINT seed $SEED" | tee -a "$OUT"; fail=1; }
done
echo "=== summary: all lam 0 seeds ===" | tee -a "$OUT"
grep -hE 'ep 12/12' logs/exposure/nodirect1024_lam0_data4m_e12_s*.log 2>/dev/null | sed 's/   MASKED.*//' | tee -a "$OUT"
echo "=== reference: full-supervision 3-seed mean 26.12 +/- 0.139 | shipped 24.58 +/- 0.055 ===" | tee -a "$OUT"
if [ "$fail" -ne 0 ]; then echo "LAM0-3SEED FAILED" | tee -a "$OUT"; exit 1; fi
echo "LAM0-3SEED COMPLETE" | tee -a "$OUT"
