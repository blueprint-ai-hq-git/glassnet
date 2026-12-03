#!/bin/bash
# RESUME THE TIME-MATCHED ARM for the seeds that are missing or short.
# Night report: gn-tmatch died with seed 0 complete (55/55), seed 1 short at 53/55 and seed 2 never started, and no TMATCH-DONE marker. The analyser refuses an arm
# whose last epoch is missing, so the honest resume is to run the seeding that is not complete rather than to stitch a 53-epoch run to a 55-epoch one.
# MEASURED, seed 0 complete: our rule 1,828 s over 10 epochs at 46.78 / 46.78 / 45.17 against plain SGD 2,729 s over 55 epochs at 39.29 / 35.02 / 35.02.
# BAR, unchanged from the original pre-registration: quote the paired mean gap over three seeds only; below three it stays INCOMPLETE.
set -uo pipefail
SEEDS="${SEEDS:?SEEDS must be a space-separated list, e.g. SEEDS='1 2'}"
ROOT="${GLASSNET_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}" || exit 1
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
export PYTHONPATH="$ROOT:$ROOT/lens/scripts:$ROOT/lens/runs/_tmp"
export CHAT_DATA_DIR="$ROOT/data/chat/prepared_bpe" TC_CONCEPTS="chat_concepts_wide"
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3
PY="$ROOT/.venv-gpu/bin/python3"
[ -x "$PY" ] || PY="$(command -v python3)"
"$PY" -c "import numpy" 2>/dev/null || { echo "REFUSING: no numpy in interpreter" >&2; exit 2; }
TR="${GLASSNET_TRAINER:-$ROOT/tools/train_chat_prefix3.py}"
[ -f "$TR" ] || { echo "REFUSING: trainer missing" >&2; exit 2; }
echo "=== TIME-MATCHED RESUME, seeds:$SEEDS ==="; date '+%F %H:%M:%S'
for SEED in $SEEDS; do
  TAG="tmatch_standard_s${SEED}"
  echo "--- $TAG $(date '+%H:%M:%S')"
  nice -n 19 ionice -c3 "$PY" -u "$TR" --d 256 --window 64 --epochs 55 --batch 32 --device gpu --assistant-only \
    --seed "$SEED" --max-windows 400000 --out "$TAG" --method standard --lr 0.4 --gates off
  echo "  EXIT=$? $TAG $(date '+%H:%M:%S')"
done
date '+%F %H:%M:%S'; echo "=== TIME-MATCHED RESUME COMPLETE ==="; touch "$ROOT/lens/runs/TMATCH-DONE"
