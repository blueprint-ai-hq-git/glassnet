#!/bin/bash
# DO THE TWO GATES HELP NOW THAT THE STEP IS CORRECT?
#
# Measured, same config, same seeds, four epochs, all paired:
#   standard, plain SGD lr 0.4, gates off            4.478 +-0.007 train loss   299.03 ppl   23.59% acc
#   our step rule at 0.4, gates OFF                  4.142 +-0.005 train loss   297.01 ppl   24.47% acc   (ahead 3 of 3 seeds)
#   our full method as shipped (relgrad 0.044 + gates) 6.588 +-0.445          805.83 ppl    8.6-12.6% acc
# The isolation arm showed both halves cost speed when the step was wrong (step rule alone +1.24 nats, gates alone +1.60 nats, at the starved step).
# Nobody has yet measured the gates at the CORRECTED step, which is the configuration this project would actually ship. That is this arm.
#
#   arm gates04   our step rule at 0.4 PLUS both gates (gap ema_band + agreement vs_probe), three seeds, four epochs
#
# BARS, written before any number exists (the reference is the gates-off arm at the same step and seeds: 4.141 / 4.148 / 4.138 final train loss):
#   KEEP   the gates improve the final training loss by at least 0.10 nats at 2 or more of 3 seeds AND no seed gets worse by more than 0.10.
#   DROP   the gates worsen it by at least 0.10 nats at 2 or more of 3 seeds. Then the shipped method is the step rule alone, and the gates are
#          published as a measured cost - kept in the code for their honesty function, switched off in the default configuration, with this number beside them.
#   NEUTRAL anything else: the gates neither help nor hurt accuracy at the corrected step, and they stay on only if they buy something measurable elsewhere
#          (they exist to catch memorisation, which this arm does not measure), which must then be measured separately before they are claimed to be worth anything.
# FALSIFIER: if all three seeds land within +-0.10 of the gates-off arm, then "our method" for accuracy purposes is the step rule alone and the gates have no
# accuracy case at all. That is published as the finding.
set -uo pipefail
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

echo "=== GATES AT THE CORRECTED STEP ==="; date '+%Y-%m-%d %H:%M:%S'
for SEED in 0 1 2; do
  TAG="gates04_s${SEED}"
  echo "--- $TAG  relgrad 0.4 + both gates  seed=$SEED  $(date '+%H:%M:%S')"
  nice -n 19 ionice -c3 "$PY" -u "$TR" \
    --d 256 --window 64 --epochs 4 --batch 32 --device gpu --assistant-only \
    --seed "$SEED" --max-windows 120000 --out "$TAG" \
    --opt relgrad --opt-lr 0.4 --gates gap+agreement --gate-variant ema_band --agree-variant vs_probe
  echo "  EXIT=$? $TAG"
done
date '+%Y-%m-%d %H:%M:%S'
echo "=== GATES ARM COMPLETE: compare lens/runs/chat/gates04_s*_history.jsonl against relgrad04_s* (gates off) ==="
touch "$ROOT/lens/runs/GATES04-DONE"
