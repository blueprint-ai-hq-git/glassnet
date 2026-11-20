#!/bin/bash
# IS THERE ANY EROSION AT ALL? Re-measured on the instrument that is not biased.
#
# The four delay-16 checkpoints (ep7000, ep7500, ep8250, ep8500) were all graded at 104 windows, and the evaluator draws from a seeded RNG,
# so 104 windows is a strict PREFIX of the 1040-window draw. On ep7000 the same checkpoint reads 1.60% (first 104 windows) against 0.43%
# (all 1040) in ranks 21-500, so prefix windows are ~5x easier. The published "monotone erosion 1.60 -> 1.47 -> 0.59 -> 0.55" was therefore
# measured on a biased instrument and has been RETRACTED. This re-measures all four at 1040 windows, which is the same protocol for each,
# so the comparison is finally apples-to-apples.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN:
#   P1 the middle band sits near 0.4-0.6% at ALL four checkpoints, i.e. NO resolvable trend - the erosion was an artefact of which windows
#      landed in the prefix
#   P2 the tail stays 0.00% at all four (0 hits in ~8700 positions each)
#   P3 the frequent band stays flat within ~2 points across the four (the frequent band was already stable at 104 windows, 16.15 -> 16.09)
# FALSIFIER for P1: a monotone decline across all four checkpoints AT 1040 WINDOWS would mean erosion is real and the retraction was itself
#   too hasty - in that case the claim gets reinstated with the corrected magnitudes.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
OUT=lens/runs/EROSION-HIGHN.txt
: > "$OUT"
echo "=== erosion re-measurement at 1040 windows, $(date '+%F %T') ===" | tee -a "$OUT"
echo "--- all four delay-16 checkpoints, identical protocol ---" | tee -a "$OUT"
env -u PYTHONPATH -u PYTHONHOME DELAY=16 EVAL_CHUNKS=1040 nice -n 19 ionice -c3 taskset -c 4,5,6,7 \
  .venv-gpu/bin/python3 -u tools/eval_delayed_split.py \
  lens/runs/chat/td16_r090_ep7000.npz \
  lens/runs/chat/td16x_r090_ep7500.npz \
  lens/runs/chat/td16x_r090_ep8250.npz \
  lens/runs/chat/td16x_r090_ep8500.npz 2>&1 | tail -20 | tee -a "$OUT"
echo "EROSION-HIGHN COMPLETE" | tee -a "$OUT"
