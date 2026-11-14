#!/bin/bash
# HIS ITEM 6, first measurement: is the model's confidence meaningful? (2026-11-14 09:20)
# Predictions are written in tools/confidence_audit.py before the run: ECE > 0.15 (over-confident), AUC >= 0.65
# (confidence still ranks correct above wrong), and wrong answers carrying > 50% confidence.
# Falsifier for P1: ECE <= 0.05 means the model IS well calibrated and the "why is it so confident" framing is wrong.
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
mkdir -p lens/runs
while pgrep -x sober > /dev/null || pgrep -x RobloxPlayer > /dev/null || pgrep -x cs2 > /dev/null; do sleep 60; done
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/confidence_audit.py \
  --ckpt lens/runs/chat/exposure_d1024_e9_s0_best.npz --windows 20000 > lens/runs/CONFIDENCE-AUDIT.txt 2>&1
rc=$?
echo "audit rc=$rc"
tail -12 lens/runs/CONFIDENCE-AUDIT.txt
# A wrapper that prints COMPLETE on failure is worse than no wrapper: on 2026-11-14 the confidence audit exited rc=1 with
# FileNotFoundError and this script still printed "COMPLETE", so the wake fired reporting success for a run that never
# happened. Only a zero exit may reach the COMPLETE line.
if [ "$rc" -ne 0 ]; then echo "audit FAILED rc=$rc"; exit "$rc"; fi
echo "audit COMPLETE"
