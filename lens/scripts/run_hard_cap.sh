#!/usr/bin/env bash
# HARD CORRECTION CAP: shipped config + structural rows + ||A_c B||_F capped at 0.5x the structural norm every 50 steps.
# Predictions BEFORE the run: lens/runs/HARD-CAP-PREDICTIONS.txt
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
OUT=lens/runs/HARD-CAP.txt
: > "$OUT"
export CHAT_DATA_DIR="$PWD/data/chat/prepared_mix_ctrl_honest"
export TC_CONCEPTS=chat_concepts_wide60
SPLIT="$PWD/data/chat/prepared_mix_ctrl_honest/split_matched_v1.npy"
if pgrep -x cs2 >/dev/null; then echo "SKIP: cs2 is running" | tee -a "$OUT"; exit 0; fi
TAG=structural_cap05_data4m_e12_s0
echo "=== arm $TAG start $(date '+%H:%M')" | tee -a "$OUT"
taskset -c 2,3 nice -n 19 ionice -c3 \
  .venv-gpu/bin/python3 -u lens/scripts/train_chat.py \
  --d 1024 --window 32 --epochs 12 --batch 512 --lr 0.4 --lr-decay 0.5 --lam-concept 1.0 --lam-act 0.0 \
  --structural-answer --structural-rank 32 --corr-norm-cap 0.5 --corr-cap-every 50 \
  --seed 0 --device gpu --assistant-only --train-turn-end --max-windows 4000000 --drop-unk --no-epoch-ckpts \
  --split-file "$SPLIT" --out "nodirect1024_$TAG" > "logs/exposure/nodirect1024_$TAG.log" 2>&1
rc=$?
if [ "$rc" -ne 0 ]; then
  echo "ARM FAILED rc=$rc" | tee -a "$OUT"; tail -10 "logs/exposure/nodirect1024_$TAG.log" | tee -a "$OUT"
  echo "HARD-CAP FAILED" | tee -a "$OUT"; exit 1
fi
grep -E "CORRECTION CAP|model:|final VAL" "logs/exposure/nodirect1024_$TAG.log" | tee -a "$OUT"
grep -c 'corr-cap at step' "logs/exposure/nodirect1024_$TAG.log" | sed 's/^/  cap applications: /' | tee -a "$OUT"
if grep -E 'ep [0-9]+/' "logs/exposure/nodirect1024_$TAG.log" | grep -qi 'nan'; then
  echo "ARM WENT NaN - void." | tee -a "$OUT"; echo "HARD-CAP FAILED" | tee -a "$OUT"; exit 1; fi
CK="lens/runs/chat/nodirect1024_${TAG}_best.npz"
echo "=== H1/H2: correction share and own-word mass" | tee -a "$OUT"
env -u PYTHONPATH -u PYTHONHOME taskset -c 0,1 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/corr_share.py --ckpt "$CK" 2>&1 | tee -a "$OUT"
env -u PYTHONPATH -u PYTHONHOME taskset -c 0,1 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/input_vs_output.py --ckpt "$CK" 2>&1 \
  | grep -E 'rows read|M1:|M2:' | tee -a "$OUT"
echo "=== H4: explain() exactness" | tee -a "$OUT"
env -u PYTHONPATH -u PYTHONHOME taskset -c 0,1 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/explain_exactness.py --ckpt "$CK" --windows 100 2>&1 \
  | grep -E 'max \|residual\||concept share' | tee -a "$OUT"
echo "HARD-CAP COMPLETE" | tee -a "$OUT"
