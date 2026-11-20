#!/bin/bash
# UNIT-COST PARITY: the last arm showed the gap is not "too few concepts", it is what a concept COSTS.
#
# MEASURED, width-matched arm (lens/runs/WIDTH-MATCH-21.txt):
#   READABLE 24,945 params  16 patches x 64 dims -> 21 concepts -> 10 classes
#   PLAIN    24,655 params  784 pixels -> 31 hidden units -> 10 classes
#   delta -1.47 points, concepts passing 20/21
# and the previous 13-concept run gave -1.53. Raising the concept count from 13 to 21 did not move the gap (0.06 points, noise), because the plain control simply grew its
# hidden layer to keep the parameter count matched.
#
# THE ARITHMETIC, which is the actual mechanism:
#   one CONCEPT unit  = 16 patches x 64 dims + 10 answer weights = 1034 params
#   one PLAIN   unit  = 784 pixels          + 10 answer weights =  794 params
#   ratio 1.30, so at matched parameters the readable model gets 68-77% of the units (21 vs 31 measured).
# A named concept sits on a WIDER input (1024 features) than a plain hidden unit (784), so every concept costs more and you can afford fewer of them.
#
# THIS ARM removes exactly that difference: d = 49 makes 16 x 49 = 784 features, identical per-unit cost to a plain hidden unit. At matched parameters the readable model
# should then be able to afford the SAME NUMBER of units as the control. If unit cost was the whole explanation, the gap closes.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN:
#   P1 the readable model's concept count and the control's hidden count come within 2 of each other (parity achieved)
#   P2 the gap moves from -1.47 to between -0.5 and +0.5 points
#   P3 honesty stays >= 85%
# FALSIFIER: with unit cost equalised, the gap is still at or below -1.0 points. Then per-unit cost was not the explanation either, and the remaining cost is the concept
# CONSTRAINT itself - the price of forcing every middle neuron to be a named, human-checkable formula.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
OUT=lens/runs/UNIT-COST-PARITY.txt
: > "$OUT"
echo "=== unit-cost parity (d=49 => 784 concept features, same as a plain unit) vs matched plain, seed 0 ===" | tee -a "$OUT"
nice -n 19 ionice -c3 taskset -c 8,9,10,11 .venv-gpu/bin/python3 -u lens/scripts/train_image.py \
    --d 49 --patch 7 --lam-concept 0.3 --epochs 24 --batch 256 --lr 0.3 --seed 0 --extra none \
    --min-support 0.002 --out parity49_s0 2>&1 | tee -a lens/runs/parity49_s0.full.log \
    | grep -E "READABLE|PLAIN|delta|concepts passing" | tee -a "$OUT"
rc=${PIPESTATUS[0]}
if [ "$rc" -ne 0 ]; then echo "ARM FAILED rc=$rc (full output: lens/runs/parity49_s0.full.log)" | tee -a "$OUT"; fi
echo "UNIT-COST-PARITY COMPLETE" | tee -a "$OUT"
