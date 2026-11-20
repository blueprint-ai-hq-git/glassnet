#!/usr/bin/env bash
# STRUCTURAL ANSWER ROWS + learned low-rank correction. One change from the shipped arm.
# Predictions BEFORE the run: lens/runs/STRUCTURAL-ARM-PREDICTIONS.txt
# Gate: the closed-form certification must pass before training; if it does not, this script refuses to train.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
OUT=lens/runs/STRUCTURAL-ANSWER.txt
: > "$OUT"
export CHAT_DATA_DIR="$PWD/data/chat/prepared_mix_ctrl_honest"
export TC_CONCEPTS=chat_concepts_wide60
SPLIT="$PWD/data/chat/prepared_mix_ctrl_honest/split_matched_v1.npy"
if pgrep -x cs2 >/dev/null; then echo "SKIP: cs2 is running" | tee -a "$OUT"; exit 0; fi
echo "=== gate: closed-form gradient certification (no finite differences, so no caching artefact)" | tee -a "$OUT"
env -u PYTHONPATH -u PYTHONHOME .venv-gpu/bin/python3 -u tools/certify_structural.py > /tmp/struct_cert.txt 2>&1
if [ $? -ne 0 ]; then
  echo "CERTIFICATION FAILED - refusing to train" | tee -a "$OUT"; tail -8 /tmp/struct_cert.txt | tee -a "$OUT"
  echo "STRUCTURAL-ANSWER FAILED" | tee -a "$OUT"; exit 1
fi
grep -E 'answer\.b|ans_A|ans_B|VERDICT' /tmp/struct_cert.txt | tee -a "$OUT"
# the model the trainer builds must be the model this arm claims: assert the flag reaches it, not just argparse
echo "=== gate 2: the trainer's own forward declares structural mode" | tee -a "$OUT"
if ! grep -q 'STRUCTURAL ANSWER ROWS' "logs/exposure/nodirect1024_structural_ac_data4m_e12_s0.log" 2>/dev/null; then
  :   # the log does not exist yet on the first pass; checked again after training below
fi
TAG=structural_ac_data4m_e12_s0
echo "=== arm $TAG start $(date '+%H:%M')" | tee -a "$OUT"
taskset -c 4,5 nice -n 19 ionice -c3 \
  .venv-gpu/bin/python3 -u lens/scripts/train_chat.py \
  --d 1024 --window 32 --epochs 12 --batch 512 --lr 0.4 --lr-decay 0.5 --lam-concept 1.0 --lam-act 0.0 \
  --structural-answer --structural-rank 32 \
  --seed 0 --device gpu --assistant-only --train-turn-end --max-windows 4000000 --drop-unk --no-epoch-ckpts \
  --split-file "$SPLIT" --out "nodirect1024_$TAG" > "logs/exposure/nodirect1024_$TAG.log" 2>&1
rc=$?
if [ "$rc" -ne 0 ]; then
  echo "ARM FAILED rc=$rc" | tee -a "$OUT"; tail -10 "logs/exposure/nodirect1024_$TAG.log" | tee -a "$OUT"
  echo "STRUCTURAL-ANSWER FAILED" | tee -a "$OUT"; exit 1
fi
grep -E "tokens per parameter|final VAL|-> [0-9]+/[0-9]+ pass|model:" "logs/exposure/nodirect1024_$TAG.log" | tee -a "$OUT"
# SILENT-NO-OP CHECK: if the trainer never declared structural mode, this was an ordinary arm wearing the name. Fail loudly.
if ! grep -q 'STRUCTURAL ANSWER ROWS' "logs/exposure/nodirect1024_$TAG.log"; then
  echo "ARM DID NOT RUN IN STRUCTURAL MODE - the flag never reached the model. Result void." | tee -a "$OUT"
  echo "STRUCTURAL-ANSWER VOID" | tee -a "$OUT"; exit 1
fi
echo "structural mode CONFIRMED in the trainer log" | tee -a "$OUT"
CK="lens/runs/chat/nodirect1024_${TAG}_best.npz"
echo "=== R1: own-word mass of the STRUCTURAL rows (explain() reads effective_answer_rows)" | tee -a "$OUT"
env -u PYTHONPATH -u PYTHONHOME taskset -c 0,1 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/input_vs_output.py --ckpt "$CK" 2>&1 \
  | grep -E 'M1:|M2:|highest' | tee -a "$OUT"
echo "=== R3: explain() exactness on the structural model" | tee -a "$OUT"
env -u PYTHONPATH -u PYTHONHOME taskset -c 0,1 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/explain_exactness.py --ckpt "$CK" --windows 100 2>&1 \
  | grep -E 'max \|residual\||concept share' | tee -a "$OUT"
echo "=== R4: input-side honesty (activations untouched by this change)" | tee -a "$OUT"
env -u PYTHONPATH -u PYTHONHOME taskset -c 0,1 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/chat_concept_independent_audit.py \
  --ckpt "$CK" --windows 4000 --device cpu --out lens/runs/STRUCTURAL-HONESTY.txt 2>&1 \
  | grep -E 'median trained|median held' | tee -a "$OUT"
echo "STRUCTURAL-ANSWER COMPLETE" | tee -a "$OUT"
