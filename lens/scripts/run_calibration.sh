#!/bin/bash
# HIS ITEM 6, the FIX: can one temperature remove the 14-point over-confidence? (2026-11-14)
# Fit on the first half of held-out windows, score on the second half. Predictions in tools/calibrate.py:
# T > 1.0, test ECE < 0.05, accuracy EXACTLY unchanged, AUC unchanged to 4dp.
# Falsifier: best T within 5% of 1.0, or test ECE still above 0.10, means the over-confidence is not a scaling problem.
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
while pgrep -x sober > /dev/null || pgrep -x RobloxPlayer > /dev/null || pgrep -x cs2 > /dev/null; do sleep 60; done
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/calibrate.py \
  --ckpt lens/runs/chat/exposure_d1024_e9_s0_best.npz --windows 20000 > lens/runs/CALIBRATION.txt 2>&1
rc=$?
echo "calibration rc=$rc"
tail -14 lens/runs/CALIBRATION.txt
# A wrapper that prints COMPLETE on failure is worse than no wrapper: on 2026-11-14 the confidence audit exited rc=1 with
# FileNotFoundError and this script still printed "COMPLETE", so the wake fired reporting success for a run that never
# happened. Only a zero exit may reach the COMPLETE line.
if [ "$rc" -ne 0 ]; then echo "calibration FAILED rc=$rc"; exit "$rc"; fi
echo "calibration COMPLETE"
