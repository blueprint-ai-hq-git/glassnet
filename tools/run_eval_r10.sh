#!/bin/bash
# Wait for the radius arm to finish, then score it. Separate unit, separate log, so a crash in the eval cannot be mistaken for a crash in the trainer.
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
while systemctl --user is-active --quiet glassnet-scan10r10; do sleep 20; done
CK=lens/runs/chat/scan10_r10_ep1500.npz
if [ ! -f "$CK" ]; then
  echo "EVAL ABORTED: $CK missing - the trainer did not reach step 1500" >> lens/runs/EVAL-R10.txt
  exit 2
fi
env -u PYTHONPATH -u PYTHONHOME taskset -c 4,5,6,7 nice -n 19 ionice -c3 \
  .venv-gpu/bin/python3 -u tools/eval_radius_arm.py "$CK" lens/runs/chat/scan9_ep1500.npz \
  >> lens/runs/EVAL-R10.txt 2>&1
echo "EVAL COMPLETE rc=$?" >> lens/runs/EVAL-R10.txt
