#!/usr/bin/env bash
# Concept-side sparsity arm, DENSITY-MATCHED control, seed 0.
# WHY THIS EXISTS (measured 2026-12-09 09:40, lens/runs/AUTOPILOT-LOG.md): the running arm
# --density-topk-concepts 20 keeps 20 of 6,256 words per concept row, i.e. 840 live wires out of
# 262,752 (0.32%) and the MEDIAN WORD receives zero concepts (denscon20_s0_ep13.npz). That is not a
# matched second point on the density curve: on the word axis, top-20 of 42 concepts is 47.6% dense.
# This arm uses the same density on the concept axis: round(20/42 * 6256) = 2,980 words per concept.
# PRE-REGISTERED BEFORE LAUNCH: held-out ASST(by-position) >= 55.0% at epoch 30 counts as "concept-side
# sparsity is free" (the word-axis top-20 arm ended at 58.67%, ours30topk20_s0_history.jsonl). Below 55.0%
# it costs accuracy. FALSIFIER: if this arm also sits near 16% at epoch 13 with the flat curve, the flag's
# implementation is wrong, not the density.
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
LOG="$ROOT/lens/runs/chat/DENSITY-CONCEPTS-MATCHED-S0-LOG.txt"
echo "=== concept-side sparsity arm, density-matched (2980 words/concept), start $(date '+%F %T') ===" >> "$LOG"
nice -n 19 ionice -c 3 "$PY" lens/runs/_tmp/train_chat_prefix3_density.py --d 256 --window 64 --epochs 30 \
    --batch 32 --assistant-only --opt relgrad --opt-lr 0.4 --seed 0 --max-windows 400000 \
    --lam-concept 0.6 --density-topk-concepts 2980 --out "densconmatch_s0" >> "$LOG" 2>&1
echo "--- train exit=$? $(date '+%F %T')" >> "$LOG"
