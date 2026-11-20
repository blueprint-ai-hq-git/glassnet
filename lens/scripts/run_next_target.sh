#!/usr/bin/env bash
# NEXT-TOKEN CONCEPT SUPERVISION: a concept fires when its OWN word is the token being predicted.
# Predictions BEFORE the run: lens/runs/NEXT-TARGET-PREDICTIONS.txt
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
OUT=lens/runs/NEXT-TARGET.txt
: > "$OUT"
export CHAT_DATA_DIR="$PWD/data/chat/prepared_mix_ctrl_honest"
export TC_CONCEPTS=chat_concepts_wide60
SPLIT="$PWD/data/chat/prepared_mix_ctrl_honest/split_matched_v1.npy"
if pgrep -x cs2 >/dev/null; then echo "SKIP: cs2 is running" | tee -a "$OUT"; exit 0; fi
TAG=nexttarget_data4m_e12_s0
echo "=== arm $TAG start $(date '+%H:%M') | concept_target=next (mode verified at step 0: labels differ from window mode)" | tee -a "$OUT"
taskset -c 6,7 nice -n 19 ionice -c3 \
  .venv-gpu/bin/python3 -u lens/scripts/train_chat.py \
  --d 1024 --window 32 --epochs 12 --batch 512 --lr 0.4 --lr-decay 0.5 --lam-concept 1.0 --lam-act 0.0 \
  --concept-target next \
  --seed 0 --device gpu --assistant-only --train-turn-end --max-windows 4000000 --drop-unk --no-epoch-ckpts \
  --split-file "$SPLIT" --out "nodirect1024_$TAG" > "logs/exposure/nodirect1024_$TAG.log" 2>&1
rc=$?
if [ "$rc" -ne 0 ]; then echo "ARM FAILED rc=$rc" | tee -a "$OUT"; tail -8 "logs/exposure/nodirect1024_$TAG.log" | tee -a "$OUT"; echo "NEXT-TARGET FAILED" | tee -a "$OUT"; exit 1; fi
grep -E "model:|final VAL" "logs/exposure/nodirect1024_$TAG.log" | tee -a "$OUT"
if grep -E 'ep [0-9]+/' "logs/exposure/nodirect1024_$TAG.log" | grep -qi nan; then echo "NaN - void" | tee -a "$OUT"; echo "NEXT-TARGET FAILED" | tee -a "$OUT"; exit 1; fi
CK="lens/runs/chat/nodirect1024_${TAG}_best.npz"
echo "=== N1: own-word mass (bar 0.10) ===" | tee -a "$OUT"
env -u PYTHONPATH -u PYTHONHOME taskset -c 0,1 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/input_vs_output.py --ckpt "$CK" 2>&1 | grep -E 'rows read|M1:|M2:|highest' | tee -a "$OUT"
echo "=== N3: honest on held-out synonyms (bar 0.70) ===" | tee -a "$OUT"
env -u PYTHONPATH -u PYTHONHOME taskset -c 0,1 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/chat_concept_independent_audit.py --ckpt "$CK" --windows 4000 --device cpu --out lens/runs/NEXT-TARGET-HONESTY.txt 2>&1 | grep -E 'median trained|median held' | tee -a "$OUT"
echo "=== N4: explain() exact ===" | tee -a "$OUT"
env -u PYTHONPATH -u PYTHONHOME taskset -c 0,1 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/explain_exactness.py --ckpt "$CK" --windows 100 2>&1 | grep -E 'max \|residual\||concept share' | tee -a "$OUT"
echo "NEXT-TARGET COMPLETE" | tee -a "$OUT"
