#!/bin/bash
# THE MEMORY CHANNEL ARM - does a SEPARATE channel beat reshaping Wh, which the frontier says it cannot?
#
# MEASURED FRONTIER, all 1500 steps, one protocol (104 chunks, SE 0.50), docs/history/CORRECTION-ORTHO-FRONTIER.md:
#   config         memory k16    held-out
#   radius 0.90      1.322%       21.02%     <- the shipped setting this arm starts from
#   radius 1.00      6.125%       18.64%
#   radius 1.05      6.695%       14.80%
#   radius 1.10      8.511%       13.06%
#   ortho s=0.98     7.121%       14.13%
#   ortho s=1.00     7.888%       13.34%
#   GATE            10.000%
# Nothing reaches 10% memory at an accuracy worth shipping, and every memory gain so far is paid for in accuracy along ONE frontier. The conclusion recorded was that a recurrent weight
# matrix cannot deliver it and the next attempt needs a SEPARATE channel.
#
# THIS ARM: resume scan11_r090_ep3000 (held-out 23.95% at 104 chunks, k16 memory 1.322%) and train 1500 more steps at the SHIPPED radius 0.9 with the memory channel injected at
# 8 slots. The channel's output projection starts at ZERO, so step 0 reproduces the resumed model exactly (verified bit-exact in tools/scan_identity_check.py --mem-zero:
# loss 9.396832162837e+00 identical to 12 significant digits, pre-existing gradient sha256 identical).
#
# THE KEY QUESTION IS NOT ACCURACY, IT IS WHETHER MEMORY RISES *WITHOUT* THE ACCURACY PRICE. The whole frontier so far says memory costs accuracy. A separate channel is the first
# mechanism here that could break that trade, because growth and forgetting are decoupled.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN:
#   P1 k=16 memory rises above 1.322% (the resumed model's own level) - the channel must actually store something
#   P2 held-out at 104 chunks stays above 21.02% (within 3 points of the resumed 23.95%), i.e. the memory does NOT cost the usual accuracy
#   P3 the learned decay moves away from its 0.9 initialisation for at least one slot (|decay - 0.9| > 0.01), proving the channel is being USED rather than ignored
# FALSIFIER: memory at or below 1.322% after 1500 steps. Then the channel is present, trainable, gradient-checked, and still does not store anything that survives 16 steps - which
# would mean the limit is not WHERE memory lives but what a 32-token window can teach, and the next question becomes the training signal rather than the architecture.
#
# 4 cores, nice 19, ionice c3. Waits for the queue so the machine is never oversubscribed.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
while systemctl --user is-active --quiet glassnet-shiftaug; do sleep 30; done
while systemctl --user is-active --quiet glassnet-conceptact2; do sleep 30; done
OUT=lens/runs/MEMCHAN-ARM.txt
: > "$OUT"
env -u PYTHONPATH -u PYTHONHOME CK_PREFIX=mem8_r090 BATCH=32 STEPS=1500 TARGET_RADIUS=0.9 DEC_LAMBDA=0.5 \
  READOUT_NORM=1 EVAL_CHUNKS=104 RESUME=lens/runs/chat/scan11_r090_ep3000.npz MEM_SLOTS=8 \
  LOG="$OUT" taskset -c 4,5,6,7 nice -n 19 ionice -c3 \
  .venv-gpu/bin/python3 -u lens/scripts/train_scan9.py 2>&1 | tail -40
echo "MEMCHAN ARM COMPLETE" | tee -a "$OUT"
