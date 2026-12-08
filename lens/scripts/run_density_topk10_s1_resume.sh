#!/usr/bin/env bash
# DENSITY ARM v2, SEED 0 - HARD top-10 constraint instead of a shrink budget.
#
# WHY IT CHANGED. The budget-2.0 arm (ours30dens_s0, stopped 2026-12-07 12:03, 9 checkpoints kept) reached only 2.23% zero answer
# weights by epoch 7 of 30 - extrapolating its own curve gives about 10% by epoch 30 with the median word still on ~40 of 42 wires.
# The reason is measurable, not mysterious: the budget spread over 334,620 steps is 1.04e-06 per step, smaller than what the
# gradient regrows between steps, so the same budget that gave 53% zeros in a 2-epoch probe cannot arrive in 30 epochs. A shrink
# cannot promise a wire count; a projection can.
#
# THIS ARM: 20 wires per word, the next point on the same curve. Chosen because top-10 cost 11.57 points at the final
# epoch (52.23% against 63.81%), so the curve needs a second point before any claim about what readability costs.
# Same recipe: after every update, keep only the 20 largest |w| in each word's column. 10 wires per word is therefore true at EVERY
# step, not hoped for at the end. Everything else is copied verbatim from run_wide_all.sh so the only difference against the
# 63.81% widened arm is the constraint.
set -uo pipefail
ROOT="${GLASSNET_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$ROOT" || exit 2
unset PYTHONPATH PYTHONHOME TC_CONCEPTS
export PYTHONPATH="$ROOT:$ROOT/lens/scripts:$ROOT/lens/runs/_tmp"
export TC_CONCEPTS=chat_concepts_wide_all
PY="$ROOT/.venv-gpu/bin/python3"; [ -x "$PY" ] || PY=python3
"$PY" -c "import numpy" 2>/dev/null || { echo "REFUSING: no numpy in $PY" >&2; exit 3; }
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export CHAT_DATA_DIR="$ROOT/data/chat/prepared_bpe"
LOG="$ROOT/lens/runs/chat/DENSITY-TOPK10-S1-RESUME-LOG.txt"
echo "=== density arm v2 seed 1 RESUME from ep22, --density-topk 10 --resume "$ROOT/lens/runs/chat/ours30topk10_s1_ep22.npz" --resume-ep 22, start $(date '+%F %T') ===" >> "$LOG"
nice -n 19 ionice -c 3 "$PY" lens/runs/_tmp/train_chat_prefix3_density.py --d 256 --window 64 --epochs 30 \
    --batch 32 --assistant-only --opt relgrad --opt-lr 0.4 --seed 1 --max-windows 400000 \
    --lam-concept 0.6 --density-topk 10 --resume "$ROOT/lens/runs/chat/ours30topk10_s1_ep22.npz" --resume-ep 22 --out "ours30topk10_s1_res" >> "$LOG" 2>&1
echo "--- train exit=$? $(date '+%F %T')" >> "$LOG"
