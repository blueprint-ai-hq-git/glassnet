#!/usr/bin/env bash
# CON200 arm - full reach with one concept per word. Seed 0.
# WHY THIS EXISTS: 8,400 wires > 6,256 words, so every word is reachable at in-degree 1.34,
# and it differs from the 2,980-word arm in one structural variable (concepts per word).
# PRE-REGISTERED BEFORE LAUNCH (GlassNet/lens/runs/PLANS.md 416.G415, and 421.C3):
#   ASST >= 50.0 %  -> one concept per word is cheap (<= 8.7 pts below the 47.6 % arms)
#   ASST <= 35.0 %  -> it costs >= 23.7 pts even at 100 % reach; withdraw "wires a reader can follow"
#   35 < ASST < 50  -> publish the curve, fund m = 500 (in-degree 3.35) as the knee locator, nothing else
# VOID if its own checkpoint does not measure in-degree 1.34 +- 0.05 and reach 100 %.
# REQUIRED OUTPUTS (421.C3): ASST at ep30; b from its own audit; names by the 419.2 test.
# This script prints the arm's own pos_weight, in-degree and reach from its own ep5 checkpoint,
# and the epoch every accuracy line came from, so none of it is assumed from m.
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
LOG="$ROOT/lens/runs/chat/DENSITY-CONCEPTS200-S0-LOG.txt"
{
  echo "=== CON200 arm (200 words/concept, full reach), start $(date '+%F %T') ==="
  echo "=== pre-registration: 416.G415 / 421.C3 (see lens/scripts/run_density_concepts200_s0.sh header) ==="
  echo "=== prediction before launch: ASST 32-42 %, in-degree 1.34, reach 100 %, names 18-34 of 40, b 0.70-0.95 ==="
} >> "$LOG"
nice -n 19 ionice -c 3 "$PY" lens/runs/_tmp/train_chat_prefix3_density.py --d 256 --window 64 --epochs 30 \
    --batch 32 --assistant-only --opt relgrad --opt-lr 0.4 --seed 0 --max-windows 400000 \
    --lam-concept 0.6 --density-topk-concepts 200 --out "denscon200_s0" >> "$LOG" 2>&1
echo "--- train exit=$? $(date '+%F %T')" >> "$LOG"
