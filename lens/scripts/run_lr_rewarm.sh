#!/bin/bash
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"   # resolved from this file, no machine path
# IS THE PLATEAU THE SCHEDULE, OR THE MODEL? Re-warm the learning rate and find out.
#
# MEASURED (docs/history/PLATEAU-MEASURED.md, 104 chunks, SE 0.50):
#   step 3000 23.95% | 4500 25.35% | 5000 25.24% | 5500 25.76% | 5750 26.01% | 6000 25.89%
#   loss 6.3261 -> 6.1303 -> 6.1148 -> 6.0826 -> 6.0662 -> 6.0640
#   plateau band over steps 4500-6000: 25.24% .. 26.01% (0.77 points against a 0.50-point SE)
#   4500 -> 6000 gained +0.54 points = 1.1 SE, an interval including zero.
#
# One explanation was never tested: by step 6000 the learning rate had decayed from 0.03 to 0.0030, so the last 1500 steps of the "plateau" ran at 10-30% of the
# starting rate. A flat curve produced by tiny steps is not the same finding as a flat curve produced by a saturated model, and the two demand different next moves.
#
# THIS ARM: resume scan12_r090_6k_ep6000 (held-out 25.89%) and train 1500 MORE steps with the learning rate re-warmed to 0.03, decaying again over those 1500 steps.
# One variable changed: the schedule. Same data, same radius 0.9, same window, same batch. This is the first arm that uses the corrected resume semantics (STEPS =
# additional steps, schedule relative to the resume point), which is what the empty-loop bug fix made possible.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN:
#   P1 if the plateau is the SCHEDULE, held-out rises above 26.01% - the top of the measured band - after 1500 re-warmed steps
#   P2 held-out loss falls below 6.0640 (the step-6000 reading), i.e. the model is still improving on the objective it is trained on
#   P3 if P1 fails, the plateau is CAPACITY OR MECHANISM, not optimisation: the next lever is width (4.7M params today) or the window, not more steps and not more lr
# FALSIFIER: held-out stays inside the plateau band 25.24-26.01% after 1500 re-warmed steps. Then the schedule is not the limiter, the "just train longer" line is
# closed for good at this scale, and the answer is capacity.
set -uo pipefail
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
OUT=lens/runs/LR-REWARM.txt
: > "$OUT"
env -u PYTHONPATH -u PYTHONHOME CK_PREFIX=rewarm_r090 BATCH=32 STEPS=1500 TARGET_RADIUS=0.9 DEC_LAMBDA=0.5 \
  READOUT_NORM=1 EVAL_CHUNKS=104 LR0=0.03 RESUME=lens/runs/chat/scan12_r090_6k_ep6000.npz \
  LOG="$OUT" taskset -c 0,1,2,3 nice -n 19 ionice -c3 \
  .venv-gpu/bin/python3 -u lens/scripts/train_scan9.py 2>&1 | tail -40
echo "LR-REWARM COMPLETE" | tee -a "$OUT"
