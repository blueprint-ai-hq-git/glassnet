#!/bin/bash
# PUSH THE RADIUS PAST 1.0: how much memory can the recurrence hold before it stops being trainable?
#
# MEASURED SO FAR, 1500 steps each, one number changed (lens/runs/EVAL-R10.txt):
#   radius 0.9  k=16 memory 0.878%  held-out 16.27%
#   radius 1.0  k=16 memory 4.730%  held-out 13.23%
# The memory gate is 10% at k=16 and no radius tried so far reaches it. The curve from 0.9 to 1.0 is steep in both directions, so the obvious question is where it peaks: does
# memory keep rising past 1.0, and at what point does the model stop learning?
#
# THIS ARM: radius 1.05 and radius 1.10, 1500 steps, two cores each so they run together.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN:
#   P1 k=16 memory keeps rising: 1.05 gives at least 6%, 1.10 gives at least 8%
#   P2 held-out accuracy keeps falling: 1.05 gives at most 12%, 1.10 at most 11%
#   P3 at 1.10 the loss curve is visibly less stable (larger gnorm noise) than at 1.05
# FALSIFIER: memory at 1.10 is NOT higher than at 1.05. Then memory saturates at a radius the model can still train at, the 10% gate is not reachable by this dial alone, and
# the recurrence needs a structurally different memory (the separate linear cell state already written and certified) rather than a bigger radius.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
( env -u PYTHONPATH -u PYTHONHOME CK_PREFIX=scan11_r105 BATCH=32 STEPS=1500 TARGET_RADIUS=1.05 DEC_LAMBDA=0.5 \
    READOUT_NORM=1 LOG=lens/runs/SCAN11-R105.txt taskset -c 8,9 nice -n 19 ionice -c3 \
    .venv-gpu/bin/python3 -u lens/scripts/train_scan9.py 2>&1 | tee -a /dev/null ) &
( env -u PYTHONPATH -u PYTHONHOME CK_PREFIX=scan11_r110 BATCH=32 STEPS=1500 TARGET_RADIUS=1.10 DEC_LAMBDA=0.5 \
    READOUT_NORM=1 LOG=lens/runs/SCAN11-R110.txt taskset -c 10,11 nice -n 19 ionice -c3 \
    .venv-gpu/bin/python3 -u lens/scripts/train_scan9.py 2>&1 | tee -a /dev/null ) &
wait
echo "RADIUS-HIGH COMPLETE"
