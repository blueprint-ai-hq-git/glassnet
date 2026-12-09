#!/usr/bin/env bash
# RESUME the density-matched control arm (densconmatch_s0) from its epoch-14 checkpoint.
# WHY: the original launch (lens/scripts/run_density_concepts_matched_s0.sh) died at epoch 14 of 30 on
# 2026-12-09 12:08 with NO error line in its log and no "--- train exit=" trailer: the wrapper shell itself
# was gone (PID 9759), i.e. the whole process group was reaped, not a python crash and not OOM
# (free -g showed 4/15 GB used, no oom-killer in the journal). The trainer was fine: ep14 held-out
# ASST(by-position) 51.97% and still rising ~1.2 points/epoch.
# The pre-registered bar is measured at epoch 30, so stopping at 14 makes the arm INVALID, not a result.
# Flags are byte-identical to the original launch; only --resume/--resume-ep are added. The RNG sidecar
# densconmatch_s0_ep14_rng.json restores the shuffle order, so the resumed run is exact, not approximate.
set -u
ROOT="/run/media/yahya/HARD DISK 4/GlassNet"
cd "$ROOT" || exit 2
unset PYTHONPATH PYTHONHOME TC_CONCEPTS
export PYTHONPATH="$ROOT:$ROOT/lens/scripts:$ROOT/lens/runs/_tmp"
export TC_CONCEPTS=chat_concepts_wide_all
PY="$ROOT/.venv-gpu/bin/python3"; [ -x "$PY" ] || PY=python3
"$PY" -c "import numpy" 2>/dev/null || { echo "REFUSING: no numpy in $PY" >&2; exit 3; }
CKPT="$ROOT/lens/runs/chat/densconmatch_s0_ep14.npz"
[ -f "$CKPT" ] || { echo "REFUSING: no checkpoint $CKPT" >&2; exit 4; }
[ -f "$ROOT/lens/runs/chat/densconmatch_s0_ep14_rng.json" ] || { echo "REFUSING: no RNG sidecar for ep14" >&2; exit 5; }
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3
export CHAT_DATA_DIR="$ROOT/data/chat/prepared_bpe"
LOG="$ROOT/lens/runs/chat/DENSITY-CONCEPTS-MATCHED-S0-RESUME-LOG.txt"
echo "=== RESUME density-matched control from ep14, start $(date '+%F %T') ===" >> "$LOG"
nice -n 19 ionice -c 3 "$PY" lens/runs/_tmp/train_chat_prefix3_density.py --d 256 --window 64 --epochs 30 \
    --batch 32 --assistant-only --opt relgrad --opt-lr 0.4 --seed 0 --max-windows 400000 \
    --lam-concept 0.6 --density-topk-concepts 2980 --out "densconmatch_s0" \
    --resume "$CKPT" --resume-ep 14 >> "$LOG" 2>&1
echo "--- train exit=$? $(date '+%F %T')" >> "$LOG"
