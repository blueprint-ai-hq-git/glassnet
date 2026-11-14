#!/bin/bash
# Is the 29.34% propped up by <unk>? (follow-up to the failure attribution, 2026-11-14)
# Predictions in tools/unk_audit.py before the run: excluding <unk> targets costs >= 0.5 pt, the model predicts <unk> on
# >= 10% of positions, and fewer than 60% of those are right. Falsifier: <unk> predictions under 2% and the exclusion
# moving accuracy by less than 0.3 pt means <unk> is not distorting the headline.
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
while pgrep -x sober > /dev/null || pgrep -x RobloxPlayer > /dev/null || pgrep -x cs2 > /dev/null; do sleep 60; done
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/unk_audit.py \
  --ckpt lens/runs/chat/exposure_d1024_e9_s0_best.npz --windows 20000 > lens/runs/UNK-AUDIT.txt 2>&1
rc=$?
echo "unk audit rc=$rc"
tail -14 lens/runs/UNK-AUDIT.txt
if [ "$rc" -ne 0 ]; then echo "UNK-AUDIT FAILED rc=$rc"; exit "$rc"; fi
echo "UNK-AUDIT COMPLETE"
