#!/bin/bash
# SECOND DRAW OF THE RE-WARM: is +1.31 points a schedule effect, or a shuffle artifact?
#
# MEASURED (lens/runs/LR-REWARM.txt, 104-chunk protocol, SE 0.50):
#   plateau  step 6000: 25.89%  loss 6.0640      <- the flat band 4500-6000 was 25.24-26.01
#   re-warm  step 6250: 26.53%  loss 5.9681
#   re-warm  step 6500: 27.27%  loss 5.9166
#   re-warm  step 6750: 27.18%  loss 5.8918
#   re-warm  step 7000: 27.32%  loss 5.8783
#   re-warm  step 7250: 27.69%  loss 5.8653
#   re-warm  step 7500: 27.20%  loss 5.8903     <- ENDPOINT: +1.31 points, 1.85 SE
# P1 (>26.01 band top) MET, P2 (loss < 6.0640) MET, falsifier did not fire, and 6 of 6 curve points sit above the old band.
#
# BUT this is ONE draw. At the endpoint the effect is 1.31 points = 1.85 SE, which is just under the 2-SE bar on a single comparison, and this project's own image line measured a
# seed-to-seed sd of 2.02 points. One arm is one draw and it cannot go on the public page as a schedule effect until a second draw agrees.
#
# THIS ARM: the identical recipe with SEED=1 instead of SEED=0. That changes BOTH the weight initialisation and the batch order (both were hardcoded to 0 before today, which
# is why every arm in this line has been n=1). It still resumes from the same base checkpoint, so this is a test that the effect is not a DATA-ORDER artifact; a fully
# independent draw would need the 6000-step base retrained at seed 1 first, which is a separate 2-hour run.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN:
#   P1 seed 1 lands above the old band top too: held-out > 26.01% at its endpoint
#   P2 the two draws agree on the SIZE of the effect within their error: |seed1 - seed0| <= 2 points (the gap sd measured at this scale was 2.02)
#   P3 loss falls below 6.0640 again - the objective improves for the same reason, not by chance
# FALSIFIER: seed 1 stays inside the old band 25.24-26.01%. Then +1.31 points was a shuffle artifact, the schedule claim is withdrawn, and the plateau stands as capacity-limited.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
# both arms this used to wait for are finished or were killed by the reboot, and the resumed memory arm is pinned to cores 0-3,
# so this runs now on 4-7 rather than waiting on a unit name that may never clear again.
OUT=lens/runs/LR-REWARM-SEED1.txt
: > "$OUT"
env -u PYTHONPATH -u PYTHONHOME CK_PREFIX=rewarm_s1_r090 BATCH=32 STEPS=1500 TARGET_RADIUS=0.9 DEC_LAMBDA=0.5 \
  READOUT_NORM=1 EVAL_CHUNKS=104 SEED=1 RESUME=lens/runs/chat/scan12_r090_6k_ep6000.npz \
  LOG="$OUT" taskset -c 4,5,6,7 nice -n 19 ionice -c3 \
  .venv-gpu/bin/python3 -u lens/scripts/train_scan9.py 2>&1 | tail -40
echo "LR-REWARM-SEED1 COMPLETE" | tee -a "$OUT"
