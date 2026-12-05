#!/bin/bash
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"   # resolved from this file, no machine path
# THE MEMORY BANK WAS ONE SLOT IN DISGUISE - break the symmetry, then re-measure.
#
# MEASURED on the first memory-channel arm (lens/runs/MEMCHAN-ARM.txt, step 3500 of 4500, 500 steps in):
#   k=16 memory  1.605%  against the resumed baseline's 1.312%   (+0.293 points, on a 10% gate)
#   held-out     21.03%  (12 chunks) vs baseline 21.03%          (no accuracy cost)
#   loss         6.3199 nats vs baseline 6.4417                  (-0.12 nats, better)
#   P3 decay     all 8 slots = 0.8580580949783325, BIT-IDENTICAL
#
# WHY the slots never differentiate, provably: M starts at zero for every slot, so every slot's score q.M is
# zero, the softmax over slots is UNIFORM, every slot receives the identical write a[b,k]*k[b], and therefore
# d_decay[k] is identical for every k forever. The 8-slot bank is mathematically ONE slot with 8x the write
# rate. That is the mechanism behind a memory gain of 0.293 points instead of something that could reach 10%.
#
# THIS ARM: the same channel, same slots, same everything, with ONE change - the per-slot decay is initialised
# from uniform(0.85, 0.95) instead of all 0.9, so the slots start different and their gradients differ.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN:
#   P1 the slots actually differentiate: max-min across the 8 learned decays > 0.005 (the symmetric arm scored 0.000000)
#   P2 k=16 memory exceeds 1.605% - the symmetric channel's reading at step 3500 - i.e. a real bank beats one slot
#   P3 no accuracy cost: held-out stays at or above the symmetric arm's own reading at the same protocol
# FALSIFIER: decays still identical, OR k=16 memory at or below 1.605% at the endpoint. Then symmetry was NOT the limiter, and the earlier falsifier branch
# stands: the limit is the training signal - a 32-token window cannot teach what has to survive 16 steps - and the next question is the window, not the bank.
set -uo pipefail
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
while systemctl --user is-active --quiet glassnet-memchan; do sleep 30; done
while systemctl --user is-active --quiet glassnet-boostrare; do sleep 30; done
OUT=lens/runs/MEMCHAN-SYM.txt
: > "$OUT"
env -u PYTHONPATH -u PYTHONHOME CK_PREFIX=mem8sym_r090 BATCH=32 STEPS=1500 TARGET_RADIUS=0.9 DEC_LAMBDA=0.5 \
  READOUT_NORM=1 EVAL_CHUNKS=104 RESUME=lens/runs/chat/scan11_r090_ep3000.npz MEM_SLOTS=8 MEM_SYM=1 \
  LOG="$OUT" taskset -c 4,5,6,7 nice -n 19 ionice -c3 \
  .venv-gpu/bin/python3 -u lens/scripts/train_scan9.py 2>&1 | tail -40
echo "MEMCHAN-SYM COMPLETE" | tee -a "$OUT"
