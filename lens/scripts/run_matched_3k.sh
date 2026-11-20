#!/bin/bash
# THE MATCHED 3000-STEP COMPARISON: does the radius buy generation at EQUAL training length?
#
# What prompted this: radius 1.0 at 3000 steps measured free-running 8.44% against the 1500-step reference's 5.00%, paired CI [+1.75,+5.44] - the first RESOLVABLE free-running
# gain in this line. But that comparison is UNMATCHED (3000 steps vs 1500), so the gain could be twice the training rather than the radius. This script runs the comparison that
# decides it: radius 1.0 vs radius 0.9, BOTH at 3000 steps.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN:
#   P1 (the debunking prediction) at matched 3000 steps the free-running difference has a bootstrap CI that INCLUDES zero - i.e. the resolvable gain measured against the
#      1500-step reference was training length, not the radius
#   P2 radius 0.9 at 3000 steps has HIGHER held-out accuracy than radius 1.0 at 3000 steps (the memory/accuracy trade persists at matched length)
#   P3 radius 1.0 still has at least 3x the k=16 memory (the radius effect on memory is structural and should NOT vanish with matching)
# FALSIFIER: if the matched free-running CI EXCLUDES zero in favour of radius 1.0, then the radius itself buys generation at equal training - a stronger finding than the
# unmatched number, and it would mean the shipped radius 0.9 was costing generation all along.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
while systemctl --user is-active --quiet glassnet-r090-3k; do sleep 20; done
OUT=lens/runs/MATCHED-3K.txt
: > "$OUT"
A=lens/runs/chat/scan11_r100_ep3000.npz
B=lens/runs/chat/scan11_r090_ep3000.npz
for f in "$A" "$B"; do
  if [ ! -f "$f" ]; then echo "ABORTED: $f missing - an arm did not reach step 3000" | tee -a "$OUT"; exit 2; fi
done
echo "=== MATCHED: radius 1.0 vs radius 0.9, both 3000 steps ===" | tee -a "$OUT"
nice -n 19 ionice -c3 taskset -c 0,1,2,3 .venv-gpu/bin/python3 -u tools/eval_radius_arm.py "$A" "$B" 2>&1 | tee -a "$OUT"
echo "MATCHED-3K COMPLETE" | tee -a "$OUT"
