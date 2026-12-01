#!/bin/bash
# WHICH PART OF OUR METHOD COSTS THE SPEED?
#
# The matched A/B (three seeds, paired) just measured: standard loop final train loss 4.478 +-0.007 and held-out perplexity 299.03, our method 6.588 +-0.445
# and 805.83, assistant-token accuracy 23.3-23.8% against 8.6-12.6%. Our method does not reach the standard arm's final loss in four epochs, while the
# standard arm is already below our arm's final loss after ONE epoch. The falsifier fired on 3 of 3 seeds.
#
# But "our method" is three things behind one switch:
#   1. our relative-gradient step rule (--opt relgrad, --opt-lr 0.0441256, a step size calibrated to reproduce plain SGD at 0.4 at d512)
#   2. our memorisation gate (--gates gap, ema_band detector)
#   3. our agreement gate (--gates agreement, vs_probe detector)
# This arm separates 1 from 2+3 with one change at a time. Everything else - model, corpus, seed, batch, epochs, windows - is identical to the A/B.
#
#   arm relgrad_only   our step rule ON,   both gates OFF
#   arm gates_only     plain SGD,          both gates ON at the method's own detectors
#   (arm standard and arm ours are already measured in the A/B, same config, same seed 0)
#
# BARS, written before any number exists (seed 0, so the comparison is against the SAME seed's measured arms - standard 4.475 / ours 6.371 at epoch 4):
#   - if relgrad_only lands near the standard arm (4.475) and gates_only lands near ours (6.371), the two GATES cost the speed.
#   - if relgrad_only lands near ours and gates_only lands near standard, the STEP RULE costs the speed.
#   - if both land in between, both contribute and the split is reported as measured.
#   - a component is called responsible when it moves the final training loss by more than 0.5 nats, which is far outside the 0.007 seed spread measured on
#     the standard arm.
# FALSIFIER: if neither arm moves the loss by 0.5 nats, then the slowdown is the INTERACTION of step rule and gates and neither is responsible alone - which
# is a different finding and would need a two-factor run before anything is claimed.
set -uo pipefail
# ROOT is the DATA tree. The published tree carries the code; the project disk carries the corpus and the run outputs.
ROOT="${GLASSNET_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}" || exit 1
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
export PYTHONPATH="$ROOT:$ROOT/lens/scripts:$ROOT/lens/runs/_tmp"
export CHAT_DATA_DIR="$ROOT/data/chat/prepared_bpe"
export TC_CONCEPTS="chat_concepts_wide"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2

PY="$ROOT/.venv-gpu/bin/python3"
[ -x "$PY" ] || PY="$(command -v python3)"
"$PY" -c "import numpy" 2>/dev/null || { echo "REFUSING: $PY cannot import numpy" >&2; exit 2; }
TR="${GLASSNET_TRAINER:-$ROOT/tools/train_chat_prefix3.py}"
[ -f "$TR" ] || { echo "REFUSING: trainer not found at $TR" >&2; exit 2; }

COMMON="--d 256 --window 64 --epochs 4 --batch 32 --device gpu --assistant-only --seed 0 --max-windows 120000"

echo "=== ISOLATION: step rule vs gates ==="; date '+%Y-%m-%d %H:%M:%S'

echo "--- diag_relgrad_only  (our step rule, gates OFF)  $(date '+%H:%M:%S')"
nice -n 19 ionice -c3 "$PY" -u "$TR" $COMMON --out diag_relgrad_only \
  --method standard --opt relgrad --opt-lr 0.0441256 --gates off
echo "  EXIT=$?"

echo "--- diag_gates_only  (plain SGD, both gates ON)  $(date '+%H:%M:%S')"
nice -n 19 ionice -c3 "$PY" -u "$TR" $COMMON --out diag_gates_only \
  --method standard --gates gap+agreement --gate-variant ema_band --agree-variant vs_probe
echo "  EXIT=$?"

date '+%Y-%m-%d %H:%M:%S'
echo "=== ISOLATION COMPLETE: compare lens/runs/chat/diag_*_history.jsonl against ab_standard_s0 and ab_ours_s0 ==="
touch "$ROOT/lens/runs/DIAG-METHOD-DONE"
