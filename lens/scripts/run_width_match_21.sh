#!/bin/bash
# IS THE 1.53-POINT GAP WIDTH OR READABILITY? Matched the parameter count last time, but NOT the unit count:
# the readable model had 13 concept units and the plain control had 21 hidden units at the same 16.7k params.
#
# Measured basis for this arm (tools/layer_breakdown.py, 4,000 held-out images, match3_s0_ep24.npz):
#   FULL 84.15% | concept layer ZEROED 10.17% | concept layer SHUFFLED 9.55%
# so the concept layer carries 100% of the accuracy and the answer layer reads per-sample content, not the layer average. The architecture works; the question is only
# whether the CONSTRAINT costs points or whether there were simply fewer units doing the work.
#
# THIS ARM: keep the same recipe and the same matched-plain control trained inside the same run, but lower the concept support floor to 0.002 so 21 named concepts
# survive (measured: 0.02 -> 16, 0.005 -> 19, 0.002 -> 21, 0.001 -> 21). The trainer sizes its plain control to the readable model's parameter count, so the
# comparison becomes 21 concept units against a similar number of free hidden units.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN:
#   P1  the gap moves toward zero from -1.53 (predicted: between -1.0 and +0.5)
#   P2  if the gap closes to within +-0.5 points, readability is FREE and the previous gap was width, not the concept constraint
#   P3  concept honesty stays at or above 85% with 21 concepts (more concepts means more chances for a label to be dishonest)
# FALSIFIER: gap still at or below -1.5 points with 21 concepts. Then width was NOT the explanation, the concept constraint itself costs, and that is the finding -
# the matched-gap number stands and the layer-by-layer fix has to look at the answer layer, not the width.
#
# The radius arm (glassnet-scan10r10) is using cores 4-7; this uses 8-11 so neither slows the other.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
OUT=lens/runs/WIDTH-MATCH-21.txt
: > "$OUT"
echo "=== 21-concept readable vs matched plain, seed 0 ===" | tee -a "$OUT"
nice -n 19 ionice -c3 taskset -c 8,9,10,11 .venv-gpu/bin/python3 -u lens/scripts/train_image.py \
    --d 64 --patch 7 --lam-concept 0.3 --epochs 24 --batch 256 --lr 0.3 --seed 0 --extra none \
    --min-support 0.002 --out match21_s0 2>&1 | tee -a lens/runs/match21_s0.full.log \
    | grep -E "READABLE|PLAIN|delta|concepts passing|concept" | tee -a "$OUT"
rc=${PIPESTATUS[0]}
if [ "$rc" -ne 0 ]; then echo "ARM FAILED rc=$rc (full output: lens/runs/match21_s0.full.log)" | tee -a "$OUT"; fi
echo "WIDTH-MATCH-21 COMPLETE" | tee -a "$OUT"
