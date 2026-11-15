#!/usr/bin/env bash
# MORE DATA: 600,000 -> 2,000,000 training windows at the shipped recipe. One change, everything else identical.
# Predictions written BEFORE this ran: lens/runs/MORE-DATA-PREDICTIONS.txt
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
OUT=lens/runs/MORE-DATA.txt
: > "$OUT"
export CHAT_DATA_DIR="$PWD/data/chat/prepared_mix_ctrl_honest"
export TC_CONCEPTS=chat_concepts_wide60
SPLIT="$PWD/data/chat/prepared_mix_ctrl_honest/split_matched_v1.npy"
if pgrep -x cs2 >/dev/null; then echo "SKIP: cs2 is running" | tee -a "$OUT"; exit 0; fi
TAG=wide60_lam1.0_data2m_s0
echo "=== arm $TAG start $(date '+%H:%M')" | tee -a "$OUT"
taskset -c 2,3 nice -n 19 ionice -c3 \
  .venv-gpu/bin/python3 -u lens/scripts/train_chat.py \
  --d 1024 --window 32 --epochs 18 --batch 512 --lr 0.4 --lr-decay 0.5 --lam-concept 1.0 --lam-act 0.0 \
  --seed 0 --device gpu --assistant-only --train-turn-end --max-windows 2000000 --drop-unk --no-epoch-ckpts \
  --split-file "$SPLIT" --out "nodirect1024_$TAG" > "logs/exposure/nodirect1024_$TAG.log" 2>&1
rc=$?
if [ "$rc" -ne 0 ]; then
  echo "ARM FAILED rc=$rc" | tee -a "$OUT"; tail -8 "logs/exposure/nodirect1024_$TAG.log" | tee -a "$OUT"
  echo "MORE-DATA FAILED" | tee -a "$OUT"; exit 1
fi
grep -E "tokens per parameter|final VAL|-> [0-9]+/[0-9]+ pass" "logs/exposure/nodirect1024_$TAG.log" | tee -a "$OUT"
echo "=== generation quality, 24 prompts, greedy and controlled - same instrument as the baseline" | tee -a "$OUT"
G="env -u PYTHONPATH -u PYTHONHOME taskset -c 0,1 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/chat_generate_compare.py"
CK="lens/runs/chat/nodirect1024_${TAG}_best.npz"
$G --ckpt "$CK" --prompts 24 --gen 24 --mode greedy 2>&1 | grep -vE '^cached:' | tee -a "$OUT"
$G --ckpt "$CK" --prompts 24 --gen 24 --mode sample --top-k 50 --rep-pen 1.3 --no-repeat3 --ban-end-first 8 2>&1 | grep -vE '^cached:' | tee -a "$OUT"
echo "=== breadth + spread" | tee -a "$OUT"
taskset -c 0,1 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/scripts/measure_activation_spread.py \
  nodirect1024_wide60_lam1.0_s0 "nodirect1024_${TAG}" 2>&1 | tee -a "$OUT"
echo "MORE-DATA COMPLETE" | tee -a "$OUT"
