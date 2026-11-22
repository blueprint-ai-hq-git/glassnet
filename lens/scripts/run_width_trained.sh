#!/bin/bash
# THE WIDTH QUESTION, MEASURED BY TRAINING (2026-11-22 16:15)
#
# Probing cannot answer it: a linear probe on the 32,768-dim concept input scores 10.4-11.7%, BELOW the 24.0% of a probe on the 36
# sigmoided concepts, because the concepts are a NON-LINEAR map of that state. So: train concept layers of different widths and compare.
#
# The architecture is the repair's target shape, and it is checked not assumed: in lens/api.py the answer head is Dense(K,V) applied to
# the concepts, logits = self.answer(h), with no bypass. So whatever accuracy is reached here is reached THROUGH the readable layer.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN:
#   P1 the 36-wide layer beats the 8-wide layer (width matters).
#   P2 the 36->72 gain is smaller than the 8->36 gain (diminishing returns).
# FALSIFIER: accuracy flat within 1.0 point across all four widths -> the COUNT is not the limit, which concepts exist is.
# GUARD: if nothing beats the most-frequent baseline by 2 points, the run gives NO verdict (nothing was learned).
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
OUT=lens/runs/WIDTH-TRAINED-$(date +%Y%m%d-%H%M).txt
env -u PYTHONPATH -u PYTHONHOME PYTHONPATH=. nice -n 19 ionice -c3 taskset -c 6,7 \
  .venv-gpu/bin/python3 -u lens/width_trained.py --windows 20000 --epochs 2 --d 64 2>&1 | tee "$OUT"
if grep -q 'OUTCOME: INVALID_INSTRUMENT' "$OUT"; then
  echo "no verdict - leaving the marker absent so this is retried at a bigger budget" | tee -a "$OUT"
else
  cp "$OUT" lens/runs/WIDTH-TRAINED-DONE
fi
