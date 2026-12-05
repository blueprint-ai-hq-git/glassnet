#!/bin/bash
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"   # resolved from this file, no machine path
# TRANSLATION AUGMENTATION: is the alignment weakness fixable?
#
# MEASURED (tools/vision_robustness.py, capadv3_s0_ep24, 3,000 held-out images):
#   clean 84.60% | brightness +0.20 78.13% | blur 82.73% | 1px shift 76.83% | 2px shift 56.77%
# The 2-pixel shift costs 27.83 points. Cause: a fixed patch grid, plus concepts (top_half_heavier, left_right_symmetric) that are alignment-sensitive by construction.
#
# THIS ARM: the same parity config, with --augment-shift 2 during training only. Evaluation stays on the CLEAN test set and on the same shifted test sets, so the question is
# whether augmentation buys shift tolerance without giving up clean accuracy.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN:
#   P1 clean accuracy drops at most 1.5 points (84.60% -> >= 83.1%): augmentation should cost a little on the clean set
#   P2 accuracy under a 2-pixel shift rises from 56.77% to at least 75%
#   P3 the clean-to-2px gap narrows from 27.83 points to under 10
# FALSIFIER: 2px-shift accuracy stays below 65%. Then the grid alignment is not an augmentable nuisance but a structural property of the architecture, and the honest disclosure
# is that the readable image model requires centred inputs.
#
# Queued behind glassnet-ortho and glassnet-fixcentre so the machine is never oversubscribed.
set -uo pipefail
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
while systemctl --user is-active --quiet glassnet-ortho || systemctl --user is-active --quiet glassnet-fixcentre; do sleep 30; done
OUT=lens/runs/SHIFT-AUG.txt
: > "$OUT"
echo "=== parity config + shift augmentation 2px, seed 0 ===" | tee -a "$OUT"
nice -n 19 ionice -c3 taskset -c 8,9,10,11 .venv-gpu/bin/python3 -u lens/scripts/train_image.py \
    --d 56 --patch 14 --lam-concept 0.3 --epochs 24 --batch 256 --lr 0.3 --seed 0 --extra none \
    --min-support 0.002 --augment-shift 2 --out shiftaug_s0 2>&1 | tee -a lens/runs/shiftaug_s0.full.log \
    | grep -E "READABLE|PLAIN|delta|concepts passing" | tee -a "$OUT"
rc=${PIPESTATUS[0]}
if [ "$rc" -ne 0 ]; then echo "ARM FAILED rc=$rc (full output: lens/runs/shiftaug_s0.full.log)" | tee -a "$OUT"; fi
echo "--- robustness of the augmented model ---" | tee -a "$OUT"
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/vision_robustness.py lens/runs/image/shiftaug_s0_ep24.npz >> "$OUT" 2>&1
echo "SHIFT-AUG COMPLETE" | tee -a "$OUT"
