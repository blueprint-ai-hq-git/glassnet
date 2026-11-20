#!/bin/bash
# THE AGE-KEY PROBE AT THREE SEEDS - the pre-registered next step after 83.20% vs 19.82% at delay 8 on one seed.
#
# Single-seed result already measured (lens/runs/AGEKEY-PROBE.txt): delay 8 agekey 83.20% vs plain 19.82% (+63.38), delay 16 57.23% vs 14.06%
# (+43.16), chance 3.12%. One seed is one seed, so this repeats it at seeds 0, 1 and 2 and reports each seed separately plus the paired delta
# per seed - never arm means alone, which is the mistake the paired-statistics rule exists to prevent.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN:
#   P1 the paired delta at delay 8 stays above +30 points on EVERY seed (not just on average)
#   P2 all three seeds show the same SIGN at every delay of 4 and above
#   P3 the plain arm's decay (delay 4 -> 16) is steeper than the agekey arm's on every seed
# FALSIFIER: any seed where the delay-8 paired delta is below +10 points -> the effect is seed-dependent and the single-seed number must be
#   replaced by that spread, not by the mean.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
echo "=== age-key delayed recall, SEEDS 0,1,2, 3000 steps, $(date '+%F %T') ==="
env -u PYTHONPATH -u PYTHONHOME STEPS=3000 DELAYS=1,2,4,8,16 SEEDS=0,1,2 nice -n 19 ionice -c3 taskset -c 8,9 \
  .venv-gpu/bin/python3 -u tools/delayed_recall_agekey.py 2>&1 | tee lens/runs/AGEKEY-SEEDS.txt | tail -22
echo "AGEKEY-SEEDS COMPLETE"
