#!/usr/bin/env bash
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"   # resolved from this file, no machine path
# WINDOW 64: the more-data arm with ONE change - context length 32 -> 64. Tests whether looping is caused by a short context.
# Predictions written BEFORE this ran: lens/runs/WINDOW64-PREDICTIONS.txt
set -uo pipefail
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
OUT=lens/runs/WINDOW64.txt
: > "$OUT"
export CHAT_DATA_DIR="$PWD/data/chat/prepared_mix_ctrl_honest"
export TC_CONCEPTS=chat_concepts_wide60
SPLIT="$PWD/data/chat/prepared_mix_ctrl_honest/split_matched_v1.npy"
if pgrep -x cs2 >/dev/null; then echo "SKIP: cs2 is running" | tee -a "$OUT"; exit 0; fi
TAG=wide60_lam1.0_data2m_w64_s0
echo "=== arm $TAG start $(date '+%H:%M')" | tee -a "$OUT"
taskset -c 2,3 nice -n 19 ionice -c3 \
  .venv-gpu/bin/python3 -u lens/scripts/train_chat.py \
  --d 1024 --window 64 --epochs 18 --batch 512 --lr 0.4 --lr-decay 0.5 --lam-concept 1.0 --lam-act 0.0 \
  --seed 0 --device gpu --assistant-only --train-turn-end --max-windows 2000000 --drop-unk --no-epoch-ckpts \
  --split-file "$SPLIT" --out "nodirect1024_$TAG" > "logs/exposure/nodirect1024_$TAG.log" 2>&1
rc=$?
if [ "$rc" -ne 0 ]; then
  echo "ARM FAILED rc=$rc" | tee -a "$OUT"; tail -8 "logs/exposure/nodirect1024_$TAG.log" | tee -a "$OUT"
  echo "WINDOW64 FAILED" | tee -a "$OUT"; exit 1
fi
grep -E "tokens per parameter|final VAL|-> [0-9]+/[0-9]+ pass" "logs/exposure/nodirect1024_$TAG.log" | tee -a "$OUT"
G="env -u PYTHONPATH -u PYTHONHOME taskset -c 0,1 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/chat_generate_compare.py"
CK="lens/runs/chat/nodirect1024_${TAG}_best.npz"
echo "=== generation, 24 prompts, same instrument as the baseline" | tee -a "$OUT"
# FALSE-COMPLETION GUARD: a crashed measurement must never end with COMPLETE. This runner printed COMPLETE at 16:10 while both
# generation calls had died on a hardcoded 32-token window, which is how the same defect was found twice before in this project.
$G --ckpt "$CK" --prompts 24 --gen 24 --mode greedy 2>&1 | grep -vE '^cached:' | tee -a "$OUT"
rc_g=${PIPESTATUS[0]}
$G --ckpt "$CK" --prompts 24 --gen 24 --mode sample --top-k 50 --rep-pen 1.3 --no-repeat3 --ban-end-first 8 2>&1 | grep -vE '^cached:' | tee -a "$OUT"
rc_c=${PIPESTATUS[0]}
if [ "$rc_g" -ne 0 ] || [ "$rc_c" -ne 0 ]; then
  echo "MEASUREMENT FAILED rc_greedy=$rc_g rc_controlled=$rc_c" | tee -a "$OUT"
  echo "WINDOW64 MEASUREMENT FAILED" | tee -a "$OUT"; exit 1
fi
echo "WINDOW64 COMPLETE" | tee -a "$OUT"
