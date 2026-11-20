#!/bin/bash
# Does MORE TRAINING ever move rare-token recall off zero? This is the line's last cheap lever.
#
# ESTABLISHED at the delay-4 endpoint (tools/eval_delayed_split.py, ranks from the training region):
#   pooled 47.30% (base 11.65) | top-20 81.74% (constant 24.87) | ranks 21-500 16.29% (constant 5.56) | TAIL 0.00% (constant 0.56)
#   and the tail has been 0/888 at 250, 500 and 1000 steps.
# The pooled number is still climbing steeply (11.65 -> 19.57 at 250 -> 47.30 at 1000), so the honest question is whether the band that
# matters is merely lagging, or is unreachable for this architecture.
#
# ONE variable changed: 1500 more steps with lr re-warmed to 0.03. Same base, same delay, same bank, same grading tool.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN:
#   P1 pooled delayed accuracy ABOVE 47.30%
#   P2 the TAIL moves off zero: at least 3 of 888 rare targets correct (0.34%+). One hit is 0.11%, so the bar is 3 hits to be above noise.
#   P3 the mid band (ranks 21-500) also rises above 16.29%
# FALSIFIER: the tail stays at 0.00% (zero of 888) after 1500 more steps -> rare-token recall is NOT reachable by training at this scale, the
#   base model's recurrent state cannot carry token identity, and the memory line closes on a measured capacity limit rather than an open question.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
OUT=lens/runs/TD4-EXTEND.txt
: > "$OUT"
env -u PYTHONPATH -u PYTHONHOME CK_PREFIX=td4x_r090 BATCH=32 STEPS=1500 TGT_DELAY=4 LR0=0.03 TARGET_RADIUS=0.9 DEC_LAMBDA=0.5 \
  READOUT_NORM=1 EVAL_CHUNKS=104 RESUME=lens/runs/chat/td4_r090_ep7000.npz MEM_SLOTS=8 MEM_SYM=1 \
  LOG="$OUT" taskset -c 8,9,10,11 nice -n 19 ionice -c3 \
  .venv-gpu/bin/python3 -u lens/scripts/train_scan9.py 2>&1 | tail -30
echo "--- grading the extension: POOLED and FREQUENCY-SPLIT, tail band is the number that decides ---" | tee -a "$OUT"
env -u PYTHONPATH -u PYTHONHOME DELAY=4 nice -n 19 ionice -c3 taskset -c 8 .venv-gpu/bin/python3 -u tools/eval_delayed.py \
  lens/runs/chat/td4x_r090_ep8500.npz 2>&1 | tail -3 | tee -a "$OUT"
env -u PYTHONPATH -u PYTHONHOME DELAY=4 nice -n 19 ionice -c3 taskset -c 8 .venv-gpu/bin/python3 -u tools/eval_delayed_split.py \
  lens/runs/chat/td4x_r090_ep8500.npz 2>&1 | tail -6 | tee -a "$OUT"
echo "TD4-EXTEND COMPLETE" | tee -a "$OUT"
