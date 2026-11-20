#!/bin/bash
# THE DELAYED-RECALL PROBE WITH THE AGE KEY - the first fair test of the readable window bank.
#
# Smoke result at 300 steps (delays 1 and 4, both arms): delay 1 = 100.00% for BOTH arms, delay 4 = agekey 31.15% / plain 29.20%.
# That corrects my own written P1 (I predicted near-chance at delay 1). Both arms solving delay 1 is NOT a leak - the window holds
# two contents there and the mean of two token embeddings still identifies one of them 100% of the time (measured). The drop to ~30%
# at delay 4 is what shows the task is real.
#
# PREDICTIONS (unchanged from the script header, P1 corrected here): P1 both arms high at delay 1 and falling by delay 4 (wiring
# sane); P2 the plain arm approaches chance by delay 8-16; P3 the agekey arm clears 50% at delay 8; P4 agekey degrades with delay.
# FALSIFIER: agekey <= plain + 5 points at delay 8 -> addressing was not the limiter and the next suspect is the read's linearity.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
echo "=== age-key delayed recall, 3000 steps, $(date '+%F %T') ==="
env -u PYTHONPATH -u PYTHONHOME STEPS=3000 DELAYS=1,2,4,8,16 nice -n 19 ionice -c3 taskset -c 8,9 \
  .venv-gpu/bin/python3 -u tools/delayed_recall_agekey.py 2>&1 | tee lens/runs/AGEKEY-PROBE.txt | tail -20
echo "AGEKEY-PROBE COMPLETE"
