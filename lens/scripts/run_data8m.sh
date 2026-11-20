#!/usr/bin/env bash
# 8M WINDOWS: one change from the shipped arm, plus the shipped T=0.7 decoder and the honesty audit in the same run.
# Predictions BEFORE the run: lens/runs/DATA8M-PREDICTIONS.txt
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
OUT=lens/runs/DATA8M.txt
: > "$OUT"
export CHAT_DATA_DIR="$PWD/data/chat/prepared_mix_ctrl_honest"
export TC_CONCEPTS=chat_concepts_wide60
SPLIT="$PWD/data/chat/prepared_mix_ctrl_honest/split_matched_v1.npy"
if pgrep -x cs2 >/dev/null; then echo "SKIP: cs2 is running" | tee -a "$OUT"; exit 0; fi
TAG=wide60_lam1.0_data8m_e12_s0
echo "=== arm $TAG start $(date '+%H:%M')" | tee -a "$OUT"
taskset -c 2,3 nice -n 19 ionice -c3 \
  .venv-gpu/bin/python3 -u lens/scripts/train_chat.py \
  --d 1024 --window 32 --epochs 12 --batch 512 --lr 0.4 --lr-decay 0.5 --lam-concept 1.0 --lam-act 0.0 \
  --seed 0 --device gpu --assistant-only --train-turn-end --max-windows 8000000 --drop-unk --no-epoch-ckpts \
  --split-file "$SPLIT" --out "nodirect1024_$TAG" > "logs/exposure/nodirect1024_$TAG.log" 2>&1
rc=$?
if [ "$rc" -ne 0 ]; then
  echo "ARM FAILED rc=$rc" | tee -a "$OUT"; tail -8 "logs/exposure/nodirect1024_$TAG.log" | tee -a "$OUT"
  echo "DATA8M FAILED" | tee -a "$OUT"; exit 1
fi
grep -E "tokens per parameter|final VAL|-> [0-9]+/[0-9]+ pass" "logs/exposure/nodirect1024_$TAG.log" | tee -a "$OUT"
CK="lens/runs/chat/nodirect1024_${TAG}_best.npz"
G="env -u PYTHONPATH -u PYTHONHOME taskset -c 0,1 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/chat_generate_real.py"
echo "=== generation at the SHIPPED decoder T=0.7 (and greedy for reference)" | tee -a "$OUT"
$G --ckpt "$CK" --prompts 24 --gen 24 --mode sample --temp 0.7 2>&1 | grep -vE '^cached:|^   G: ' | tee -a "$OUT"
[ "${PIPESTATUS[0]}" -ne 0 ] && { echo "MEASUREMENT FAILED" | tee -a "$OUT"; echo "DATA8M FAILED" | tee -a "$OUT"; exit 1; }
$G --ckpt "$CK" --prompts 24 --gen 24 --mode greedy 2>&1 | grep -vE '^cached:|^   G: ' | tee -a "$OUT"
[ "${PIPESTATUS[0]}" -ne 0 ] && { echo "MEASUREMENT FAILED" | tee -a "$OUT"; echo "DATA8M FAILED" | tee -a "$OUT"; exit 1; }
echo "=== D4: the meaning gap" | tee -a "$OUT"
taskset -c 0,1 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/chat_concept_independent_audit.py \
  --ckpt "$CK" --windows 4000 --device cpu --out lens/runs/DATA8M-HONESTY.txt 2>&1 \
  | grep -E 'median trained|median held|below 0.60' | tee -a "$OUT"
[ "${PIPESTATUS[0]}" -ne 0 ] && { echo "HONESTY FAILED" | tee -a "$OUT"; echo "DATA8M FAILED" | tee -a "$OUT"; exit 1; }
echo "=== explanation exactness (must not degrade)" | tee -a "$OUT"
taskset -c 0,1 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/explain_exactness.py --ckpt "$CK" --windows 100 2>&1 \
  | grep -E 'max \\|residual\\||concept share' | tee -a "$OUT"
echo "DATA8M COMPLETE" | tee -a "$OUT"
