#!/bin/bash
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"   # resolved from this file, no machine path
# GIVE THE READABLE MODEL MORE UNITS THAN THE CONTROL. If the 1.5 points are pure capacity, this closes them; if they are the constraint, it does not.
#
# WHAT IS NOW RULED OUT, by measurement, not argument:
#   13 concepts, d=64            -1.53 points   (lens/runs/MATCHED-GAP-3SEED.txt)
#   21 concepts, d=64            -1.47 points   (lens/runs/WIDTH-MATCH-21.txt)
#   21 concepts, d=49 parity     -1.46 points   (lens/runs/UNIT-COST-PARITY.txt) <- falsifier for unit cost FIRED
#   answer-head linearity        +0.26 points from 40 pair rules, +0.95 from ALL 78 pairs, still below plain
#                                (tools/rule_answer_probe.py) <- falsifier for the head FIRED
# so: not width, not per-unit cost, not the linear answer layer. The concept layer's own representation is the ceiling.
#
# THIS ARM: patch 14 x d 56 = 4 patches x 56 = 224 features per concept unit, so one concept costs 234 params against a plain unit's 794. At matched parameters the readable
# model can therefore afford roughly THREE TIMES the control's units (expected ~34 concepts vs the control's ~24). No previous arm ever gave readable more units than the
# control - every one gave it fewer and then blamed the difference on readability.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN:
#   P1 readable fields at least 30 concept units against the control's ~24 (a capacity ADVANTAGE, confirmed from the printed shapes)
#   P2 the gap moves to within +-0.5 points, i.e. readability costs essentially nothing once the readable model is not starved
#   P3 concept honesty stays >= 85%
# FALSIFIER: with a 25%+ unit advantage the gap is still at or below -1.0 points. Then capacity is not the explanation either, the constraint itself is the price, and the
# honest position becomes: readability costs ~1.5 points at matched capacity and that is the number the project reports.
set -uo pipefail
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
OUT=lens/runs/CAPACITY-ADVANTAGE.txt
: > "$OUT"
echo "=== readable with a unit ADVANTAGE (patch 14 x d 56) vs matched plain, seed 0 ===" | tee -a "$OUT"
nice -n 19 ionice -c3 taskset -c 8,9,10,11 .venv-gpu/bin/python3 -u lens/scripts/train_image.py \
    --d 56 --patch 14 --lam-concept 0.3 --epochs 24 --batch 256 --lr 0.3 --seed 0 --extra none \
    --min-support 0.002 --out capadv_s0 2>&1 | tee -a lens/runs/capadv_s0.full.log \
    | grep -E "READABLE|PLAIN|delta|concepts passing" | tee -a "$OUT"
rc=${PIPESTATUS[0]}
if [ "$rc" -ne 0 ]; then echo "ARM FAILED rc=$rc (full output: lens/runs/capadv_s0.full.log)" | tee -a "$OUT"; fi
echo "CAPACITY-ADVANTAGE COMPLETE" | tee -a "$OUT"
