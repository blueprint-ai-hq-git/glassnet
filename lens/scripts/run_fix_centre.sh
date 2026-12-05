#!/bin/bash
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"   # resolved from this file, no machine path
# FIX THE ONE UNRELIABLE CONCEPT, AT THREE SEEDS.
#
# MEASURED (tools/honesty_all_seeds.py, 4,000 held-out images, all 8 parity checkpoints):
#   seed:        0      1      2      3      4      5      6      7
#   pass:     20/21  21/21  20/21  20/21  21/21  21/21  20/21  20/21
#   centre_heavier AUROC: 0.2889 0.6336 0.5095 0.2903 0.5999 0.7741 0.4643 0.4282
#   -> centre_heavier is the ONLY concept that ever fails, and it fails in 5 of 8 seeds. No other concept fails in any seed.
#
# So it is systematic but not universal: at support 96.9% the neuron sometimes learns something real (AUROC 0.77 at seed 5) and sometimes inverts (0.29 at seeds 0 and 3).
# A concept whose honesty depends on the seed cannot be shipped as readable. NOTE this refines the earlier single-seed claim of "below chance": that was true at seed 0, not at
# every seed.
#
# THE FIX, unchanged: same formula, sharper claim - threshold 0.05 -> 0.40 (~1 sd above the training mean), support 96.9% -> 23.45%, still 21 concepts at the 0.002 floor.
# This arm now runs THREE seeds, because one seed is exactly what produced the over-strong claim above.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN:
#   P1 centre_heavier passes in 3 of 3 seeds (AUROC above 0.55 in every one), against 3 of 8 at the old threshold
#   P2 its AUROC spread narrows: range across the 3 seeds below 0.25 (it was 0.29-0.77, a range of 0.49)
#   P3 overall accuracy stays within 0.5 points of 84.62%
# FALSIFIER: centre_heavier still fails in 2 or more of the 3 seeds. Then the threshold is not the problem and the concept is DROPPED per project doctrine rather than kept as a
# name whose meaning depends on the initialisation.
set -uo pipefail
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
while systemctl --user is-active --quiet glassnet-ortho; do sleep 30; done
OUT=lens/runs/FIX-CENTRE.txt
: > "$OUT"
for s in 0 1 2; do
  echo "=== parity config with centre_heavier threshold 0.40 (was 0.05), seed $s ===" | tee -a "$OUT"
  nice -n 19 ionice -c3 taskset -c 8,9,10,11 .venv-gpu/bin/python3 -u lens/scripts/train_image.py \
      --d 56 --patch 14 --lam-concept 0.3 --epochs 24 --batch 256 --lr 0.3 --seed "$s" --extra none \
      --min-support 0.002 --out fixc3_s$s 2>&1 | tee -a lens/runs/fixc3_s$s.full.log \
      | grep -E "READABLE|PLAIN|delta|concepts passing" | tee -a "$OUT"
  rc=${PIPESTATUS[0]}
  if [ "$rc" -ne 0 ]; then echo "ARM FAILED seed=$s rc=$rc (full output: lens/runs/fixc3_s$s.full.log)" | tee -a "$OUT"; continue; fi
  echo "--- per-concept honesty, seed $s ---" | tee -a "$OUT"
  nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/concept_honesty_detail.py lens/runs/image/fixc3_s${s}_ep24.npz 2>&1 \
    | grep -E "FAILED|failing concepts|centre_heavier" | tee -a "$OUT"
done
echo "FIX-CENTRE COMPLETE" | tee -a "$OUT"
