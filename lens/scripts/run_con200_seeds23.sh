#!/usr/bin/env bash
# CON200 seeds 2 and 3, both arms - the power replicate. Written 2026-12-10 15:2x.
# WHY: lens/runs/CON200-POWER-PREREG-SEEDS23.txt - the same-arm seed offset at ep16 is +4.28, equal to the
# 4.23 contrast the seed-0 pair measured, so one seed per arm cannot decide the question.
# RUN IT ONLY AFTER lens/scripts/run_con200_seed1_pair.sh has finished (it owns the CPU core now).
# Decision rule is fixed in the pre-registration above; do not edit it after seeing these numbers.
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
COMMON="--d 256 --window 64 --epochs 30 --batch 32 --assistant-only --opt relgrad --opt-lr 0.4 --max-windows 400000 --lam-concept 0.6 --density-topk-concepts 200"

for SEED in 2 3; do
  for ARM in s1b s1; do
    if [ "$ARM" = "s1b" ]; then FLAG="--freeze-mask"; else FLAG="--density-partition"; fi
    OUT="denscon200_${ARM}_seed${SEED}"
    LOG="$ROOT/lens/runs/chat/DENSITY-CONCEPTS200-${ARM^^}-SEED${SEED}-LOG.txt"
    echo "=== $ARM seed $SEED start $(date -Is) ===" >> "$LOG"
    nice -n 19 ionice -c 3 "$PY" lens/runs/_tmp/train_chat_prefix3_density.py $COMMON \
        --seed "$SEED" $FLAG --out "$OUT" >> "$LOG" 2>&1
    echo "--- $ARM seed $SEED train exit=$? $(date -Is)" >> "$LOG"
  done
done
echo "=== seeds 2-3 all four arms DONE $(date -Is) ===" >> \
  "$ROOT/lens/runs/chat/DENSITY-CONCEPTS200-S1-SEED3-LOG.txt"
