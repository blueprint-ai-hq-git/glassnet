#!/usr/bin/env bash
# DENSITY ARM, SEED 0 - the widened 42-concept arm plus ONE knob: --lam-density 2.0.
#
# WHY BUDGET 2.0 AND WHY ONE KNOB. The budget probe (lens/runs/chat/DENSITY-PROBE2-LOG.txt, 2 epochs, matched control) measured:
#   budget 0.0 -> 0.00% of answer weights zero, 26 wires/word, 26.54% masked acc   (control)
#   budget 0.5 -> 6.90% zero, 26 wires/word, 26.58%   (+0.04, no cost)
#   budget 1.0 -> 24.23% zero, 21 wires/word, 26.41%  (-0.13)
#   budget 2.0 -> 53.15% zero, 10 wires/word, 26.17%  (-0.37)
# Budget 2.0 is the only point that actually reaches a human-readable number of wires (median 10 of 26), which is the point of the
# exercise, at a measured cost of 0.37 points after two epochs. Everything else is copied verbatim from run_wide_all.sh so that the
# only difference against the 63.81% widened arm is the density knob.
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
LOG="$ROOT/lens/runs/chat/DENSITY-ARM-S0-LOG.txt"
echo "=== density arm seed 0, lam-density 2.0, start $(date '+%F %T') ===" >> "$LOG"
nice -n 19 ionice -c 3 "$PY" lens/runs/_tmp/train_chat_prefix3_density.py --d 256 --window 64 --epochs 30 \
    --batch 32 --assistant-only --opt relgrad --opt-lr 0.4 --seed 0 --max-windows 400000 \
    --lam-concept 0.6 --lam-density 2.0 --out "ours30dens_s0" >> "$LOG" 2>&1
echo "--- train exit=$? $(date '+%F %T')" >> "$LOG"
