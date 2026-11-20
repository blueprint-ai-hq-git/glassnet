#!/bin/bash
# EXTEND THE BEST ARM TO 6000 STEPS - the matched comparison said training length is the lever, not the clamp.
#
# MEASURED (lens/runs/MATCHED-3K.txt, both arms 3000 steps matched):
#   radius 0.9    held-out 21.03%   free-running 6.88%   k=16 memory 1.312%
#   radius 1.0    held-out 16.80%   free-running 8.44%   k=16 memory 4.434%   (free-running CI [-0.38,+3.56] NOT RESOLVABLE)
# and at radius 0.9, going 1500 -> 3000 steps moved held-out 16.27% -> 21.03% (+4.76 points), memory 0.878% -> 1.312%, free-running 5.00% -> 6.88%.
# So the largest measured effect in this whole line is DOUBLING THE TRAINING at the radius already shipped. This arm doubles it again, 3000 -> 6000, using the RESUME path
# (first real use of it on a long run).
#
# NOTE ON THE RESUME: scan11_r090_ep3000.npz was written before rng capture existed, so it has no rng_state. The trainer will log "rng state restored: NO" and continue the
# weights exactly with a fresh shuffle - correct behaviour, and recorded rather than assumed.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN:
#   P1 held-out accuracy keeps climbing: at least 24% at 6000 steps (from 21.03% at 3000)
#   P2 free-running rises above 8% (from 6.88% at 3000, and above radius-1.0's 8.44% at 3000 which was unresolvable)
#   P3 k=16 memory rises above 2% (from 1.312% at 3000) - memory should improve with training even at radius 0.9
# FALSIFIER: held-out at or below 21.5% at 6000 steps. Then returns have flattened at this scale, this recipe is capacity-limited, and the next lever is width or data rather
# than steps - which would end the "just train longer" line with a measured floor instead of another doubling.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
env -u PYTHONPATH -u PYTHONHOME CK_PREFIX=scan12_r090_6k BATCH=32 STEPS=6000 TARGET_RADIUS=0.9 DEC_LAMBDA=0.5 \
  READOUT_NORM=1 RESUME=lens/runs/chat/scan11_r090_ep3000.npz LOG=lens/runs/SCAN12-R090-6K.txt \
  taskset -c 4,5,6,7 nice -n 19 ionice -c3 \
  .venv-gpu/bin/python3 -u lens/scripts/train_scan9.py 2>&1 | tee -a /dev/null
