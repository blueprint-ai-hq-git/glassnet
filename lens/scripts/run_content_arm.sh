#!/usr/bin/env bash
# ROW-CONTENT ARM: shipped config + --lam-answer-content 2.0 (about 13% of the measured CE gradient at init).
# Predictions BEFORE the run: lens/runs/CONTENT-ARM-PREDICTIONS.txt
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
OUT=lens/runs/CONTENT-ARM.txt
: > "$OUT"
export CHAT_DATA_DIR="$PWD/data/chat/prepared_mix_ctrl_honest"
export TC_CONCEPTS=chat_concepts_wide60
SPLIT="$PWD/data/chat/prepared_mix_ctrl_honest/split_matched_v1.npy"
if pgrep -x cs2 >/dev/null; then echo "SKIP: cs2 is running" | tee -a "$OUT"; exit 0; fi
# the term's own verification runs first, every time - gradient check then wiring check, and refuse to train if either fails
env -u PYTHONPATH -u PYTHONHOME .venv-gpu/bin/python3 -u tools/output_concept_penalty.py > /tmp/ocp2.txt 2>&1 || {
  echo "GRADIENT CHECK FAILED - refusing to train" | tee -a "$OUT"; tail -6 /tmp/ocp2.txt | tee -a "$OUT"; echo "CONTENT-ARM FAILED" | tee -a "$OUT"; exit 1; }
grep -E 'max ABS error|VERDICT' /tmp/ocp2.txt | tee -a "$OUT"
env -u PYTHONPATH -u PYTHONHOME .venv-gpu/bin/python3 -u tools/smoke_answer_content.py > /tmp/ocp2s.txt 2>&1 || {
  echo "WIRING CHECK FAILED - refusing to train" | tee -a "$OUT"; tail -6 /tmp/ocp2s.txt | tee -a "$OUT"; echo "CONTENT-ARM FAILED" | tee -a "$OUT"; exit 1; }
grep -E 'VERDICT' /tmp/ocp2s.txt | tee -a "$OUT"
TAG=content_lam2_data4m_e12_s0
echo "=== arm $TAG start $(date '+%H:%M')" | tee -a "$OUT"
taskset -c 0,1 nice -n 19 ionice -c3 \
  .venv-gpu/bin/python3 -u lens/scripts/train_chat.py \
  --d 1024 --window 32 --epochs 12 --batch 512 --lr 0.4 --lr-decay 0.5 --lam-concept 1.0 --lam-act 0.0 \
  --lam-answer-content 2.0 \
  --seed 0 --device gpu --assistant-only --train-turn-end --max-windows 4000000 --drop-unk --no-epoch-ckpts \
  --split-file "$SPLIT" --out "nodirect1024_$TAG" > "logs/exposure/nodirect1024_$TAG.log" 2>&1
rc=$?
if [ "$rc" -ne 0 ]; then
  echo "ARM FAILED rc=$rc" | tee -a "$OUT"; tail -10 "logs/exposure/nodirect1024_$TAG.log" | tee -a "$OUT"
  echo "CONTENT-ARM FAILED" | tee -a "$OUT"; exit 1
fi
grep -E "model:|final VAL" "logs/exposure/nodirect1024_$TAG.log" | tee -a "$OUT"
if grep -E 'ep [0-9]+/' "logs/exposure/nodirect1024_$TAG.log" | grep -qi 'nan'; then
  echo "ARM WENT NaN - result void." | tee -a "$OUT"; echo "CONTENT-ARM FAILED" | tee -a "$OUT"; exit 1; fi
CK="lens/runs/chat/nodirect1024_${TAG}_best.npz"
echo "=== Z1: own-word mass of the trained rows" | tee -a "$OUT"
env -u PYTHONPATH -u PYTHONHOME taskset -c 0,2 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/input_vs_output.py --ckpt "$CK" 2>&1 \
  | grep -E 'rows read|M1:|M2:|highest' | tee -a "$OUT"
echo "=== Z3: explain() exactness" | tee -a "$OUT"
env -u PYTHONPATH -u PYTHONHOME taskset -c 0,2 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/explain_exactness.py --ckpt "$CK" --windows 100 2>&1 \
  | grep -E 'max \|residual\||concept share' | tee -a "$OUT"
echo "CONTENT-ARM COMPLETE" | tee -a "$OUT"
