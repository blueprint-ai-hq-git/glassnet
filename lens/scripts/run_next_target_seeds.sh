#!/usr/bin/env bash
# NEXT-TARGET seeds 1 and 2: the accuracy claim (25.97 vs shipped 24.58) needs the same 3-seed bar the shipped number carries.
# Prediction BEFORE the run (lens/runs/NEXT-TARGET-PREDICTIONS.txt, N2): VAAL between 15 and 22 - already exceeded at seed 0. Added prediction
# for the seed bar: all three seeds above the shipped 3-seed upper edge 24.64%, because seed 0 beat it by 1.39 points and the seed spread on
# this recipe has been 0.055 sd, so a mean near 25.9 +/- 0.15 is predicted. Falsifier: any seed at or below 23.6% => the 1.39-point gain is
# seed luck, not the supervision change.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
OUT=lens/runs/NEXT-TARGET-3SEED.txt
: > "$OUT"
export CHAT_DATA_DIR="$PWD/data/chat/prepared_mix_ctrl_honest"
export TC_CONCEPTS=chat_concepts_wide60
SPLIT="$PWD/data/chat/prepared_mix_ctrl_honest/split_matched_v1.npy"
fail=0
for SEED in 1 2; do
  if pgrep -x cs2 >/dev/null; then echo "SKIP seed $SEED: cs2 running" | tee -a "$OUT"; continue; fi
  TAG="nexttarget_data4m_e12_s${SEED}"
  echo "=== $TAG start $(date '+%H:%M')" | tee -a "$OUT"
  taskset -c 6,7 nice -n 19 ionice -c3 \
    .venv-gpu/bin/python3 -u lens/scripts/train_chat.py \
    --d 1024 --window 32 --epochs 12 --batch 512 --lr 0.4 --lr-decay 0.5 --lam-concept 1.0 --lam-act 0.0 \
    --concept-target next \
    --seed "$SEED" --device gpu --assistant-only --train-turn-end --max-windows 4000000 --drop-unk --no-epoch-ckpts \
    --split-file "$SPLIT" --out "nodirect1024_$TAG" > "logs/exposure/nodirect1024_$TAG.log" 2>&1
  rc=$?
  if [ "$rc" -ne 0 ]; then echo "SEED $SEED FAILED rc=$rc" | tee -a "$OUT"; tail -6 "logs/exposure/nodirect1024_$TAG.log" | tee -a "$OUT"; fail=1; continue; fi
  grep -E 'ep 12/12' "logs/exposure/nodirect1024_$TAG.log" | sed 's/   MASKED.*//' | tee -a "$OUT"
done
echo "=== 3-seed endpoint summary ===" | tee -a "$OUT"
grep -hE 'ep 12/12' logs/exposure/nodirect1024_nexttarget_data4m_e12_s*.log | sed 's/   MASKED.*//' | tee -a "$OUT"
if [ "$fail" -ne 0 ]; then echo "SEED-SET FAILED" | tee -a "$OUT"; exit 1; fi
echo "SEED-SET COMPLETE" | tee -a "$OUT"
