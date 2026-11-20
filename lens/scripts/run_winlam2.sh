#!/usr/bin/env bash
# Window labels at lam 2.0: is 0.292 coverage a ceiling or a point on a rising curve? Predictions: lens/runs/WINLAM2-PREDICTIONS.txt
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
OUT=lens/runs/WINLAM2.txt
: > "$OUT"
export CHAT_DATA_DIR="$PWD/data/chat/prepared_mix_ctrl_honest"
export TC_CONCEPTS=chat_concepts_wide60
SPLIT="$PWD/data/chat/prepared_mix_ctrl_honest/split_matched_v1.npy"
if pgrep -x cs2 >/dev/null; then echo "SKIP: cs2 running" | tee -a "$OUT"; exit 0; fi
TAG=window_lam2.0_data4m_e12_s0
echo "=== $TAG start $(date '+%H:%M') (window labels, lam 2.0) ===" | tee -a "$OUT"
taskset -c 6,7 nice -n 19 ionice -c3 \
  .venv-gpu/bin/python3 -u lens/scripts/train_chat.py \
  --d 1024 --window 32 --epochs 12 --batch 512 --lr 0.4 --lr-decay 0.5 --lam-concept 2.0 --lam-act 0.0 \
  --seed 0 --device gpu --assistant-only --train-turn-end --max-windows 4000000 --drop-unk --no-epoch-ckpts \
  --split-file "$SPLIT" --out "nodirect1024_$TAG" > "logs/exposure/nodirect1024_$TAG.log" 2>&1
rc=$?
if [ "$rc" -ne 0 ]; then echo "ARM FAILED rc=$rc" | tee -a "$OUT"; tail -8 "logs/exposure/nodirect1024_$TAG.log" | tee -a "$OUT"; echo "WINLAM2 FAILED" | tee -a "$OUT"; exit 1; fi
LINE=$(grep -E 'ep 12/12' "logs/exposure/nodirect1024_$TAG.log" | sed 's/   MASKED.*//')
echo "$LINE" | tee -a "$OUT"
[ -z "$LINE" ] && { echo "MISSING ENDPOINT" | tee -a "$OUT"; echo "WINLAM2 FAILED" | tee -a "$OUT"; exit 1; }
CK="lens/runs/chat/nodirect1024_${TAG}_best.npz"
echo "=== coverage (ceiling test: > 0.292 means still rising) ===" | tee -a "$OUT"
raw=$(mktemp)
env -u PYTHONPATH -u PYTHONHOME taskset -c 6,7 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/chat_generate_real.py \
  --ckpt "$CK" --prompts 12 --gen 40 --mode sample --temp 0.7 > "$raw" 2>&1
grep -iE 'repetition|coverage|KL\(' "$raw" | tee -a "$OUT"
for m in repetition coverage kl; do grep -qi "$m" "$raw" || { echo "MISSING METRIC: $m" | tee -a "$OUT"; rm -f "$raw"; echo "WINLAM2 FAILED" | tee -a "$OUT"; exit 1; }; done
rm -f "$raw"
echo "=== reference: window lam 1.0 24.58 / cov 0.292 | window lam 0.5 25.38 / cov 0.133 | next-token lam 0.5 26.52 / cov 0.167 | none 27.01 / cov 0.190 ===" | tee -a "$OUT"
echo "WINLAM2 COMPLETE" | tee -a "$OUT"
