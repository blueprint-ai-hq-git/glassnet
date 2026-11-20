#!/usr/bin/env bash
# CONSTRAINED CORRECTION: shipped config + structural rows + rank-32 correction PRICED by lam*mean||A_c B||^2.
# Predictions BEFORE the run: lens/runs/CORR-NORM-3-PREDICTIONS.txt (lam 2.0e-4 DERIVED from measured gradient norms; lam 30 and lam 1.0 both diverged to NaN and are recorded as such)
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
OUT=lens/runs/CORR-NORM.txt
: > "$OUT"
export CHAT_DATA_DIR="$PWD/data/chat/prepared_mix_ctrl_honest"
export TC_CONCEPTS=chat_concepts_wide60
SPLIT="$PWD/data/chat/prepared_mix_ctrl_honest/split_matched_v1.npy"
if pgrep -x cs2 >/dev/null; then echo "SKIP: cs2 is running" | tee -a "$OUT"; exit 0; fi
env -u PYTHONPATH -u PYTHONHOME .venv-gpu/bin/python3 -u tools/certify_structural.py > /tmp/cert2.txt 2>&1 || {
  echo "CERTIFICATION FAILED - refusing to train" | tee -a "$OUT"; tail -6 /tmp/cert2.txt | tee -a "$OUT"; echo "CORR-NORM FAILED" | tee -a "$OUT"; exit 1; }
grep -E 'answer\.b|ans_A|ans_B|VERDICT' /tmp/cert2.txt | tee -a "$OUT"
TAG=structural_cn2e4_data4m_e12_s0
echo "=== arm $TAG start $(date '+%H:%M')" | tee -a "$OUT"
taskset -c 6,7 nice -n 19 ionice -c3 \
  .venv-gpu/bin/python3 -u lens/scripts/train_chat.py \
  --d 1024 --window 32 --epochs 12 --batch 512 --lr 0.4 --lr-decay 0.5 --lam-concept 1.0 --lam-act 0.0 \
  --structural-answer --structural-rank 32 --lam-corr-norm 2.0e-4 \
  --seed 0 --device gpu --assistant-only --train-turn-end --max-windows 4000000 --drop-unk --no-epoch-ckpts \
  --split-file "$SPLIT" --out "nodirect1024_$TAG" > "logs/exposure/nodirect1024_$TAG.log" 2>&1
rc=$?
if [ "$rc" -ne 0 ]; then
  echo "ARM FAILED rc=$rc" | tee -a "$OUT"; tail -10 "logs/exposure/nodirect1024_$TAG.log" | tee -a "$OUT"
  echo "CORR-NORM FAILED" | tee -a "$OUT"; exit 1
fi
grep -E "model:|tokens per parameter|final VAL" "logs/exposure/nodirect1024_$TAG.log" | tee -a "$OUT"
# FALSE-COMPLETION GUARD: a run that went NaN still exits 0 and still prints a VAL line. lam 30 did exactly that at 09:30.
if grep -E 'ep [0-9]+/' "logs/exposure/nodirect1024_$TAG.log" | grep -qi 'nan'; then
  echo "ARM WENT NaN - training diverged. Result void." | tee -a "$OUT"
  echo "CORR-NORM FAILED" | tee -a "$OUT"; exit 1
fi
grep -q 'STRUCTURAL ANSWER ROWS' "logs/exposure/nodirect1024_$TAG.log" || {
  echo "ARM DID NOT RUN IN STRUCTURAL MODE - result void." | tee -a "$OUT"; echo "CORR-NORM VOID" | tee -a "$OUT"; exit 1; }
CK="lens/runs/chat/nodirect1024_${TAG}_best.npz"
echo "=== N1/N2: correction energy share and own-word mass" | tee -a "$OUT"
env -u PYTHONPATH -u PYTHONHOME taskset -c 0,1 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/corr_share.py --ckpt "$CK" 2>&1 | tee -a "$OUT"
env -u PYTHONPATH -u PYTHONHOME taskset -c 0,1 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/input_vs_output.py --ckpt "$CK" 2>&1 \
  | grep -E 'rows read|M1:|M2:' | tee -a "$OUT"
echo "=== N4: explain() exactness" | tee -a "$OUT"
env -u PYTHONPATH -u PYTHONHOME taskset -c 0,1 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/explain_exactness.py --ckpt "$CK" --windows 100 2>&1 \
  | grep -E 'max \|residual\||concept share' | tee -a "$OUT"
echo "CORR-NORM COMPLETE" | tee -a "$OUT"
