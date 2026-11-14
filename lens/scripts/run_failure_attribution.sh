#!/bin/bash
# LOOK INSIDE FIRST: where is the model's 29% going? (2026-11-14)
# Predictions written in tools/failure_attribution.py before the run: in-window targets score >= 2x out-of-window ones,
# >= 60% of correct predictions are copies from the window, and the top-200 targets cover >= 50% of positions while
# beating overall accuracy. Falsifier: in-window within 20% relative of out-of-window means copying is NOT the main
# mechanism and the next lever is somewhere else.
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
while pgrep -x sober > /dev/null || pgrep -x RobloxPlayer > /dev/null || pgrep -x cs2 > /dev/null; do sleep 60; done
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/failure_attribution.py \
  --ckpt lens/runs/chat/exposure_d1024_e9_s0_best.npz --windows 20000 > lens/runs/FAILURE-ATTRIBUTION.txt 2>&1
rc=$?
echo "attribution rc=$rc"
tail -20 lens/runs/FAILURE-ATTRIBUTION.txt
# A wrapper that prints COMPLETE on failure is worse than no wrapper: on 2026-11-14 the confidence audit exited rc=1 with
# FileNotFoundError and this script still printed "COMPLETE", so the wake fired reporting success for a run that never
# happened. Only a zero exit may reach the COMPLETE line.
if [ "$rc" -ne 0 ]; then echo "attribution FAILED rc=$rc"; exit "$rc"; fi
echo "attribution COMPLETE"
