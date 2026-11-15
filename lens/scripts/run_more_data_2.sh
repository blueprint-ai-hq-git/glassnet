#!/usr/bin/env bash
# MORE DATA 2: 4M windows at 12 epochs (one change from the best arm). Generation measured through the REAL forward.
# Predictions BEFORE the run: lens/runs/MORE-DATA-2-PREDICTIONS.txt
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
OUT=lens/runs/MORE-DATA-2.txt
: > "$OUT"
export CHAT_DATA_DIR="$PWD/data/chat/prepared_mix_ctrl_honest"
export TC_CONCEPTS=chat_concepts_wide60
SPLIT="$PWD/data/chat/prepared_mix_ctrl_honest/split_matched_v1.npy"
if pgrep -x cs2 >/dev/null; then echo "SKIP: cs2 is running" | tee -a "$OUT"; exit 0; fi
TAG=wide60_lam1.0_data4m_e12_s0
echo "=== arm $TAG start $(date '+%H:%M')" | tee -a "$OUT"
taskset -c 2,3 nice -n 19 ionice -c3 \
  .venv-gpu/bin/python3 -u lens/scripts/train_chat.py \
  --d 1024 --window 32 --epochs 12 --batch 512 --lr 0.4 --lr-decay 0.5 --lam-concept 1.0 --lam-act 0.0 \
  --seed 0 --device gpu --assistant-only --train-turn-end --max-windows 4000000 --drop-unk --no-epoch-ckpts \
  --split-file "$SPLIT" --out "nodirect1024_$TAG" > "logs/exposure/nodirect1024_$TAG.log" 2>&1
rc=$?
if [ "$rc" -ne 0 ]; then
  echo "ARM FAILED rc=$rc" | tee -a "$OUT"; tail -8 "logs/exposure/nodirect1024_$TAG.log" | tee -a "$OUT"
  echo "MORE-DATA-2 FAILED" | tee -a "$OUT"; exit 1
fi
grep -E "tokens per parameter|final VAL|-> [0-9]+/[0-9]+ pass" "logs/exposure/nodirect1024_$TAG.log" | tee -a "$OUT"
echo "=== generation through the REAL forward (same instrument as the baseline)" | tee -a "$OUT"
G="env -u PYTHONPATH -u PYTHONHOME taskset -c 0,1 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/chat_generate_real.py"
$G --ckpt "lens/runs/chat/nodirect1024_${TAG}_best.npz" --prompts 24 --gen 24 --mode greedy 2>&1 | grep -vE '^cached:' | tee -a "$OUT"
rcg=${PIPESTATUS[0]}
if [ "$rcg" -ne 0 ]; then echo "MEASUREMENT FAILED rc=$rcg" | tee -a "$OUT"; echo "MORE-DATA-2 FAILED" | tee -a "$OUT"; exit 1; fi
echo "MORE-DATA-2 COMPLETE" | tee -a "$OUT"
