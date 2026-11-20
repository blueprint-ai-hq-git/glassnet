#!/usr/bin/env bash
# PRICED + SCALED structural rows: --lam-corr-norm 2.0e-4 --structural-scale 10 (one change from the corr-norm arm: the scale).
# Predictions BEFORE the run: lens/runs/SCALE-2-PREDICTIONS.txt (scale 10, not 70: the pre-test showed 70 destroys accuracy and that
# scaling does not raise own-word mass at all)
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
OUT=lens/runs/SCALE.txt
: > "$OUT"
export CHAT_DATA_DIR="$PWD/data/chat/prepared_mix_ctrl_honest"
export TC_CONCEPTS=chat_concepts_wide60
SPLIT="$PWD/data/chat/prepared_mix_ctrl_honest/split_matched_v1.npy"
if pgrep -x cs2 >/dev/null; then echo "SKIP: cs2 is running" | tee -a "$OUT"; exit 0; fi
TAG=structural_scale10_data4m_e12_s0
echo "=== arm $TAG start $(date '+%H:%M')" | tee -a "$OUT"
taskset -c 10,11 nice -n 19 ionice -c3 \
  .venv-gpu/bin/python3 -u lens/scripts/train_chat.py \
  --d 1024 --window 32 --epochs 12 --batch 512 --lr 0.4 --lr-decay 0.5 --lam-concept 1.0 --lam-act 0.0 \
  --structural-answer --structural-rank 32 --lam-corr-norm 2.0e-4 --structural-scale 10 \
  --seed 0 --device gpu --assistant-only --train-turn-end --max-windows 4000000 --drop-unk --no-epoch-ckpts \
  --split-file "$SPLIT" --out "nodirect1024_$TAG" > "logs/exposure/nodirect1024_$TAG.log" 2>&1
rc=$?
if [ "$rc" -ne 0 ]; then
  echo "ARM FAILED rc=$rc" | tee -a "$OUT"; tail -10 "logs/exposure/nodirect1024_$TAG.log" | tee -a "$OUT"
  echo "SCALE FAILED" | tee -a "$OUT"; exit 1
fi
grep -E "model:|final VAL" "logs/exposure/nodirect1024_$TAG.log" | tee -a "$OUT"
if grep -E 'ep [0-9]+/' "logs/exposure/nodirect1024_$TAG.log" | grep -qi 'nan'; then
  echo "ARM WENT NaN - result void." | tee -a "$OUT"; echo "SCALE FAILED" | tee -a "$OUT"; exit 1; fi
grep -q 'STRUCTURAL ANSWER ROWS' "logs/exposure/nodirect1024_$TAG.log" || {
  echo "ARM DID NOT RUN IN STRUCTURAL MODE - void." | tee -a "$OUT"; echo "SCALE VOID" | tee -a "$OUT"; exit 1; }
CK="lens/runs/chat/nodirect1024_${TAG}_best.npz"
echo "=== S1: correction share (must fall below 0.10) and S2: own-word mass (must exceed 0.10)" | tee -a "$OUT"
env -u PYTHONPATH -u PYTHONHOME taskset -c 0,1 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/corr_share.py --ckpt "$CK" 2>&1 | tee -a "$OUT"
env -u PYTHONPATH -u PYTHONHOME taskset -c 0,1 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/input_vs_output.py --ckpt "$CK" 2>&1 \
  | grep -E 'rows read|M1:|M2:|highest' | tee -a "$OUT"
echo "=== S4: explain() exactness" | tee -a "$OUT"
env -u PYTHONPATH -u PYTHONHOME taskset -c 0,1 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/explain_exactness.py --ckpt "$CK" --windows 100 2>&1 \
  | grep -E 'max \|residual\||concept share' | tee -a "$OUT"
echo "SCALE COMPLETE" | tee -a "$OUT"
