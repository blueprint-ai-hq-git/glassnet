#!/usr/bin/env bash
# C3 / FREEZE-EP13 - PLANS round 73, section 433 C3 (rank 3).
# Question: are the 9.37 points of S1-vs-S0 the COVERAGE forcing or the OWNERSHIP MOTION?
# Resume the VOID arm denscon200_s0 from its ep13 checkpoint with --density-partition for 3 epochs,
# so the only change from S0's own continued run is that the mask is rebuilt from the resumed weights
# and then held by the partition rule (joint test of freeze + coverage, as pre-registered in the plan).
# Control is FREE and exact: S0's own ep14/15/16 from the same weights, same seed, saved RNG state.
# Env block copied from run_density_concepts200_s1_resume.sh, the invocation that actually works:
#   PYTHONPATH must carry lens/scripts (chat_concepts lives there), TC_CONCEPTS names the concept module.
set -u
ROOT="/run/media/yahya/HARD DISK 4/GlassNet"
cd "$ROOT" || exit 2
unset PYTHONPATH PYTHONHOME TC_CONCEPTS
export PYTHONPATH="$ROOT:$ROOT/lens/scripts:$ROOT/lens/runs/_tmp"
export TC_CONCEPTS=chat_concepts_wide_all
PY="$ROOT/.venv-gpu/bin/python3"; [ -x "$PY" ] || PY=python3
"$PY" -c "import numpy" 2>/dev/null || { echo "REFUSING: no numpy in $PY" >&2; exit 3; }
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3
export CHAT_DATA_DIR="$ROOT/data/chat/prepared_bpe"
LOG="$ROOT/lens/runs/chat/FREEZE-EP13-LOG.txt"
RESUME_CK="$ROOT/lens/runs/chat/denscon200_s0_ep13.npz"
RESUME_EP=13
[ -f "$RESUME_CK" ] || { echo "REFUSING: resume checkpoint missing: $RESUME_CK" >&2; exit 4; }
{
  echo "=== FREEZE-EP13 launch $(date -Is) ==="
  echo "resume source: denscon200_s0_ep13.npz (epoch 13), rng sidecar denscon200_s0_ep13_rng.json"
  echo "control (S0 own, denscon200_s0_history.jsonl): ep13 35.24 | ep14 35.76 ep15 36.13 ep16 36.06"
  echo "gate G437 pre-registered: >=34.56 freeze nearly free | <=31.06 ownership motion | between = publish the split"
} >> "$LOG"
nice -n 19 ionice -c 3 "$PY" lens/runs/_tmp/train_chat_prefix3_density.py \
  --d 256 --window 64 --epochs 16 --batch 32 --assistant-only --opt relgrad --opt-lr 0.4 --seed 0 \
  --max-windows 400000 --lam-concept 0.6 --density-topk-concepts 200 --density-partition \
  --resume "$RESUME_CK" --resume-ep "$RESUME_EP" \
  --out denscon200_s0frozenf13 >> "$LOG" 2>&1
rc=$?
echo "--- FREEZE-EP13 train exit=$rc $(date -Is)" >> "$LOG"
exit "$rc"
