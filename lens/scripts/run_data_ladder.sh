#!/bin/bash
# DOES IT LEARN RULES OR MEMORISE EXAMPLES? The data-budget ladder.
#
# WHY: the image line has only ever been read at the full 60,000-image budget, where seen accuracy was 91.20% against 87.95% unseen, a gap of 3.25 points.
# One budget cannot say whether smaller budgets memorise: at 12.5% of the data there are only 7,500 training images for a model with 15,977 parameters, so a
# memorising model has every opportunity to show a large seen/unseen gap, and a model that learns rules keeps the gap small. This runs the same architecture,
# seed, schedule and front-end at 12.5, 25, 50 and 100 percent of the training data, three seeds each, and reports the gap at every budget.
#
# HOW THE SUBSET IS BUILT: the trainer's own --train-n takes the first N entries of a seed-0 permutation, so the budgets are NESTED: the 7,500 images in the
# smallest arm are a subset of the 15,000, and so on. That is what makes the ladder a ladder rather than four unrelated runs.
#
# WHAT IT DOES NOT SHOW: train_acc is accumulated over the training stream during each epoch, so it is an online figure rather than a fresh pass over the
# frozen subset. It is compared only against the same quantity at other budgets, never published as a headline accuracy.
set -uo pipefail
ROOT="${GLASSNET_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
[ -f "$ROOT/lens/scripts/train_image.py" ] || { echo "REFUSING: not the project tree ($ROOT)" >&2; exit 2; }
cd "$ROOT" || exit 2
unset PYTHONPATH PYTHONHOME
PY="$ROOT/.venv-gpu/bin/python3"
[ -x "$PY" ] || PY=python3
"$PY" -c "import numpy" 2>/dev/null || { echo "REFUSING: $PY cannot import numpy" >&2; exit 3; }

export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
LOG="$ROOT/lens/runs/image/DATALADDER-LOG.txt"
mkdir -p "$ROOT/lens/runs/image"
rm -f "$ROOT/lens/runs/image/DATALADDER-DONE"

echo "=== data ladder v2 start $(date '+%F %T') root=$ROOT py=$PY (v2: seed in the artefact tag) ===" >> "$LOG"
for n in 7500 15000 30000 60000; do
    for s in 0 1 2; do
        # the seed MUST be in the tag: the trainer writes {out}_log.json and {out}_ep{ep}.npz with no seed in the name, so without this the three
        # seeds at a budget overwrite each other. Found 2026-12-03: the first launch produced 4 log files for 12 runs and reported COMPLETE.
        tag="dataladder_${n}_s${s}"
        echo "--- train_n=$n seed=$s $(date '+%F %T')" >> "$LOG"
        nice -n 19 ionice -c3 "$PY" lens/scripts/train_image.py \
            --train-n "$n" --seed "$s" --epochs 24 --patch-relu --out "$tag" >> "$LOG" 2>&1
        echo "EXIT=$? train_n=$n seed=$s $(date '+%F %T')" >> "$LOG"
    done
done
echo "=== data ladder COMPLETE $(date '+%F %T') ===" >> "$LOG"
printf 'complete %s\n' "$(date '+%F %T')" > "$ROOT/lens/runs/image/DATALADDER-DONE"
