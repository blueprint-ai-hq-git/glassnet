#!/usr/bin/env bash
# Window labels at half strength: does breadth survive weaker window supervision? Predictions: lens/runs/WINDOW-LAM-PREDICTIONS.txt
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
OUT=lens/runs/WINDOW-LAM.txt
: > "$OUT"
export CHAT_DATA_DIR="$PWD/data/chat/prepared_mix_ctrl_honest"
export TC_CONCEPTS=chat_concepts_wide60
SPLIT="$PWD/data/chat/prepared_mix_ctrl_honest/split_matched_v1.npy"
if pgrep -x cs2 >/dev/null; then echo "SKIP: cs2 running" | tee -a "$OUT"; exit 0; fi
TAG=window_lam0.5_data4m_e12_s0
echo "=== $TAG start $(date '+%H:%M') (window labels, lam 0.5) ===" | tee -a "$OUT"
taskset -c 6,7 nice -n 19 ionice -c3 \
  .venv-gpu/bin/python3 -u lens/scripts/train_chat.py \
  --d 1024 --window 32 --epochs 12 --batch 512 --lr 0.4 --lr-decay 0.5 --lam-concept 0.5 --lam-act 0.0 \
  --seed 0 --device gpu --assistant-only --train-turn-end --max-windows 4000000 --drop-unk --no-epoch-ckpts \
  --split-file "$SPLIT" --out "nodirect1024_$TAG" > "logs/exposure/nodirect1024_$TAG.log" 2>&1
rc=$?
if [ "$rc" -ne 0 ]; then echo "ARM FAILED rc=$rc" | tee -a "$OUT"; tail -8 "logs/exposure/nodirect1024_$TAG.log" | tee -a "$OUT"; echo "WINDOW-LAM FAILED" | tee -a "$OUT"; exit 1; fi
LINE=$(grep -E 'ep 12/12' "logs/exposure/nodirect1024_$TAG.log" | sed 's/   MASKED.*//')
echo "$LINE" | tee -a "$OUT"
[ -z "$LINE" ] && { echo "MISSING ENDPOINT" | tee -a "$OUT"; echo "WINDOW-LAM FAILED" | tee -a "$OUT"; exit 1; }
CK="lens/runs/chat/nodirect1024_${TAG}_best.npz"
echo "=== coverage gate (promote if >= 0.27) ===" | tee -a "$OUT"
raw=$(mktemp)
env -u PYTHONPATH -u PYTHONHOME taskset -c 6,7 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/chat_generate_real.py \
  --ckpt "$CK" --prompts 12 --gen 40 --mode sample --temp 0.7 > "$raw" 2>&1
grep -iE 'repetition|coverage|KL\(' "$raw" | tee -a "$OUT"
for m in repetition coverage kl; do grep -qi "$m" "$raw" || { echo "MISSING METRIC: $m" | tee -a "$OUT"; rm -f "$raw"; echo "WINDOW-LAM FAILED" | tee -a "$OUT"; exit 1; }; done
rm -f "$raw"
echo "=== reference: shipped window lam 1.0 24.58 / cov 0.292 | next-token lam 0.5 26.52 / cov 0.167 | no supervision 27.01 / cov 0.190 ===" | tee -a "$OUT"
echo "WINDOW-LAM COMPLETE" | tee -a "$OUT"
