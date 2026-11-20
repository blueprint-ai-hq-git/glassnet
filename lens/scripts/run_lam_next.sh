#!/usr/bin/env bash
# IS THE ACCURACY/BREADTH TRADE A DIAL? Same next-token arm, lower supervision strength, 12 epochs, two settings.
# Predictions BEFORE the run: lens/runs/LAM-NEXT-PREDICTIONS.txt
# Flag-reference rule: the train_chat.py invocation below is copied verbatim from run_next_target_seeds.sh with ONLY --lam-concept and the tag changed.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
OUT=lens/runs/LAM-NEXT.txt
: > "$OUT"
export CHAT_DATA_DIR="$PWD/data/chat/prepared_mix_ctrl_honest"
export TC_CONCEPTS=chat_concepts_wide60
SPLIT="$PWD/data/chat/prepared_mix_ctrl_honest/split_matched_v1.npy"
fail=0
for LAM in 0.5 0.25; do
  if pgrep -x cs2 >/dev/null; then echo "SKIP lam $LAM: cs2 running" | tee -a "$OUT"; continue; fi
  TAG="nexttarget_lam${LAM}_data4m_e12_s0"
  echo "=== $TAG start $(date '+%H:%M') ===" | tee -a "$OUT"
  taskset -c 6,7 nice -n 19 ionice -c3 \
    .venv-gpu/bin/python3 -u lens/scripts/train_chat.py \
    --d 1024 --window 32 --epochs 12 --batch 512 --lr 0.4 --lr-decay 0.5 --lam-concept "$LAM" --lam-act 0.0 \
    --concept-target next \
    --seed 0 --device gpu --assistant-only --train-turn-end --max-windows 4000000 --drop-unk --no-epoch-ckpts \
    --split-file "$SPLIT" --out "nodirect1024_$TAG" > "logs/exposure/nodirect1024_$TAG.log" 2>&1
  rc=$?
  if [ "$rc" -ne 0 ]; then echo "LAM $LAM FAILED rc=$rc" | tee -a "$OUT"; tail -6 "logs/exposure/nodirect1024_$TAG.log" | tee -a "$OUT"; fail=1; continue; fi
  LINE=$(grep -E 'ep 12/12' "logs/exposure/nodirect1024_$TAG.log" | sed 's/   MASKED.*//')
  echo "$LINE" | tee -a "$OUT"
  [ -z "$LINE" ] && { echo "MISSING ENDPOINT for lam $LAM" | tee -a "$OUT"; fail=1; }
done
echo "=== reference: lam 1.0 next-target VAL 26.12 (3-seed mean), coverage 0.173 | shipped VAL 24.58, coverage 0.292 ===" | tee -a "$OUT"
if [ "$fail" -ne 0 ]; then echo "LAM-NEXT FAILED" | tee -a "$OUT"; exit 1; fi
echo "LAM-NEXT TRAINING COMPLETE (decode metrics follow only for an arm meeting coverage>=0.27 and VAL>=25.2)" | tee -a "$OUT"
