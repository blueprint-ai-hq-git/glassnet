#!/usr/bin/env bash
# TWO STEPS ON ONE QUEUE: (1) decode gate for lam 0.25, (2) the lam 0 control. Predictions: lens/runs/LAM0-PREDICTIONS.txt
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
OUT=lens/runs/LAM0.txt
: > "$OUT"
export CHAT_DATA_DIR="$PWD/data/chat/prepared_mix_ctrl_honest"
export TC_CONCEPTS=chat_concepts_wide60
SPLIT="$PWD/data/chat/prepared_mix_ctrl_honest/split_matched_v1.npy"
fail=0
# STEP 1: does lam 0.25 recover coverage? (it clears VAL >= 25.2 at 26.69)
CK25=lens/runs/chat/nodirect1024_nexttarget_lam0.25_data4m_e12_s0_best.npz
if [ -f "$CK25" ]; then
  echo "=== lam 0.25 decode (coverage gate: promote if >= 0.27) ===" | tee -a "$OUT"
  raw=$(mktemp)
  env -u PYTHONPATH -u PYTHONHOME taskset -c 6,7 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/chat_generate_real.py \
    --ckpt "$CK25" --prompts 12 --gen 40 --mode sample --temp 0.7 > "$raw" 2>&1
  grep -iE 'repetition|coverage|KL\(' "$raw" | tee -a "$OUT"
  for m in repetition coverage kl; do grep -qi "$m" "$raw" || { echo "MISSING METRIC: $m" | tee -a "$OUT"; fail=1; }; done
  rm -f "$raw"
else
  echo "SKIP lam 0.25 decode: checkpoint missing" | tee -a "$OUT"
fi
# STEP 2: the lam 0 control
if pgrep -x cs2 >/dev/null; then echo "SKIP lam 0: cs2 running" | tee -a "$OUT"; echo "LAM0 STOPPED" | tee -a "$OUT"; exit 0; fi
TAG=lam0_data4m_e12_s0
echo "=== $TAG start $(date '+%H:%M') ===" | tee -a "$OUT"
taskset -c 6,7 nice -n 19 ionice -c3 \
  .venv-gpu/bin/python3 -u lens/scripts/train_chat.py \
  --d 1024 --window 32 --epochs 12 --batch 512 --lr 0.4 --lr-decay 0.5 --lam-concept 0.0 --lam-act 0.0 \
  --concept-target next \
  --seed 0 --device gpu --assistant-only --train-turn-end --max-windows 4000000 --drop-unk --no-epoch-ckpts \
  --split-file "$SPLIT" --out "nodirect1024_$TAG" > "logs/exposure/nodirect1024_$TAG.log" 2>&1
rc=$?
if [ "$rc" -ne 0 ]; then echo "LAM0 FAILED rc=$rc" | tee -a "$OUT"; tail -6 "logs/exposure/nodirect1024_$TAG.log" | tee -a "$OUT"; echo "LAM0 FAILED" | tee -a "$OUT"; exit 1; fi
LINE=$(grep -E 'ep 12/12' "logs/exposure/nodirect1024_$TAG.log" | sed 's/   MASKED.*//')
echo "$LINE" | tee -a "$OUT"
[ -z "$LINE" ] && { echo "MISSING ENDPOINT lam 0" | tee -a "$OUT"; fail=1; }
echo "=== reference: lam 1.0 26.12 (3-seed) | lam 0.5 26.52 | lam 0.25 26.69 | shipped window labels 24.58 ===" | tee -a "$OUT"
if [ "$fail" -ne 0 ]; then echo "LAM0 FAILED" | tee -a "$OUT"; exit 1; fi
echo "LAM0 COMPLETE" | tee -a "$OUT"
