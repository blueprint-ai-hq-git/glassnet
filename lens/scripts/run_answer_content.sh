#!/usr/bin/env bash
# OUTPUT-SIDE CONCEPT SUPERVISION: the shipped arm plus ONE new term (--lam-answer-content 1.0).
# Predictions BEFORE the run: lens/runs/ANSWER-CONTENT-PREDICTIONS.txt
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
OUT=lens/runs/ANSWER-CONTENT.txt
: > "$OUT"
export CHAT_DATA_DIR="$PWD/data/chat/prepared_mix_ctrl_honest"
export TC_CONCEPTS=chat_concepts_wide60
SPLIT="$PWD/data/chat/prepared_mix_ctrl_honest/split_matched_v1.npy"
if pgrep -x cs2 >/dev/null; then echo "SKIP: cs2 is running" | tee -a "$OUT"; exit 0; fi
# the term must be verified before it trains: gradient check + wiring check, in this script, every time
env -u PYTHONPATH -u PYTHONHOME .venv-gpu/bin/python3 -u tools/output_concept_penalty.py > /tmp/ocp_check.txt 2>&1
if [ $? -ne 0 ]; then echo "GRADIENT CHECK FAILED - refusing to train" | tee -a "$OUT"; tail -5 /tmp/ocp_check.txt | tee -a "$OUT"; echo "ANSWER-CONTENT FAILED" | tee -a "$OUT"; exit 1; fi
grep -E 'max ABS error|VERDICT' /tmp/ocp_check.txt | tee -a "$OUT"
env -u PYTHONPATH -u PYTHONHOME .venv-gpu/bin/python3 -u tools/smoke_answer_content.py > /tmp/ocp_smoke.txt 2>&1
if [ $? -ne 0 ]; then echo "WIRING CHECK FAILED - refusing to train" | tee -a "$OUT"; tail -5 /tmp/ocp_smoke.txt | tee -a "$OUT"; echo "ANSWER-CONTENT FAILED" | tee -a "$OUT"; exit 1; fi
grep -E 'VERDICT' /tmp/ocp_smoke.txt | tee -a "$OUT"
TAG=wide60_lam1.0_ac1.0_data4m_e12_s0
echo "=== arm $TAG start $(date '+%H:%M')" | tee -a "$OUT"
taskset -c 2,3 nice -n 19 ionice -c3 \
  .venv-gpu/bin/python3 -u lens/scripts/train_chat.py \
  --d 1024 --window 32 --epochs 12 --batch 512 --lr 0.4 --lr-decay 0.5 --lam-concept 1.0 --lam-act 0.0 \
  --lam-answer-content 1.0 \
  --seed 0 --device gpu --assistant-only --train-turn-end --max-windows 4000000 --drop-unk --no-epoch-ckpts \
  --split-file "$SPLIT" --out "nodirect1024_$TAG" > "logs/exposure/nodirect1024_$TAG.log" 2>&1
rc=$?
if [ "$rc" -ne 0 ]; then
  echo "ARM FAILED rc=$rc" | tee -a "$OUT"; tail -8 "logs/exposure/nodirect1024_$TAG.log" | tee -a "$OUT"
  echo "ANSWER-CONTENT FAILED" | tee -a "$OUT"; exit 1
fi
grep -E "tokens per parameter|final VAL|-> [0-9]+/[0-9]+ pass" "logs/exposure/nodirect1024_$TAG.log" | tee -a "$OUT"
CK="lens/runs/chat/nodirect1024_${TAG}_best.npz"
echo "=== A1: own-word mass, and A4: explanation exactness" | tee -a "$OUT"
env -u PYTHONPATH -u PYTHONHOME taskset -c 0,1 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/input_vs_output.py --ckpt "$CK" 2>&1 \
  | grep -E 'M1:|M2:|M3:|highest' | tee -a "$OUT"
env -u PYTHONPATH -u PYTHONHOME taskset -c 0,1 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/explain_exactness.py --ckpt "$CK" --windows 100 2>&1 \
  | grep -E 'max \|residual\||concept share' | tee -a "$OUT"
echo "=== A3: input-side honesty (should be roughly unchanged)" | tee -a "$OUT"
env -u PYTHONPATH -u PYTHONHOME taskset -c 0,1 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/chat_concept_independent_audit.py \
  --ckpt "$CK" --windows 4000 --device cpu --out lens/runs/ANSWER-CONTENT-HONESTY.txt 2>&1 \
  | grep -E 'median trained|median held|below 0.60' | tee -a "$OUT"
echo "=== generation at the shipped decoder T=0.7" | tee -a "$OUT"
env -u PYTHONPATH -u PYTHONHOME taskset -c 0,1 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/chat_generate_real.py \
  --ckpt "$CK" --prompts 24 --gen 24 --mode sample --temp 0.7 2>&1 | grep -vE '^cached:|^   G: ' | tee -a "$OUT"
echo "ANSWER-CONTENT COMPLETE" | tee -a "$OUT"
