#!/bin/bash
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"   # resolved from this file, no machine path
# ORTHOGONAL RECURRENCE. The clamp was the wrong dial, and this is the measurement that says so.
#
# tools/saturation_probe.py on scan10_r10_ep1500.npz (the radius-1.0 checkpoint):
#   Wh spectral radius 1.0000 | largest singular value 1.9601 | MEAN singular value 0.8424
#   the memory operator diag(1 - tanh^2) @ Wh has mean singular value 0.7618
#   tanh saturation: 0.00% of units beyond |preactivation| 2.0, mean |preactivation| 0.269
#   0.7618^16 predicts 1.29% retention at k=16; 4.730% was measured
# So the recurrence does not forget because tanh saturates (it does not), and not because of the spectral radius (already 1.0). It forgets because the AVERAGE singular
# value is 0.84 and the memory operator's average is 0.76: most directions shrink 24% per step. `renorm_recurrent` constrains the spectral radius, which is not the quantity
# that carries a perturbation through time - a non-normal matrix can have radius 1.0 and still shrink almost everything.
#
# THIS ARM projects Wh onto an orthogonal matrix every step (all singular values exactly 1), with a slightly contractive variant at 0.98 because perfect gain everywhere
# can make the loss surface rough.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN:
#   P1 k=16 memory rises ABOVE the 10% gate at scale 1.0 - this is the first arm with a mechanism that should reach it
#   P2 scale 1.0 trains worse than 0.98 on held-out accuracy (a perfectly expansive loop is harder to fit), 0.98 stays within 2 points of the radius-1.0 arm's 13.23%
#   P3 the memory operator's mean singular value rises above 0.90 (measured by tools/saturation_probe.py on the finished checkpoint)
# FALSIFIER: k=16 memory stays below 6% with an orthogonal matrix. Then the weight matrix is not the explanation either, the decay comes from somewhere else in the path
# (embedding or readout), and the next probe is there rather than on the recurrence.
#
# Waits for glassnet-rhigh to finish first so the machine is never oversubscribed; runs both scales sequentially on the same 4 cores.
set -uo pipefail
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
while systemctl --user is-active --quiet glassnet-rhigh; do sleep 30; done
for s in 1.0 0.98; do
  TAG=$(echo "$s" | tr -d '.')
  env -u PYTHONPATH -u PYTHONHOME CK_PREFIX=ortho_s$TAG BATCH=32 STEPS=1500 ORTHO=1 ORTHO_SCALE=$s DEC_LAMBDA=0.5 \
    READOUT_NORM=1 LOG=lens/runs/ORTHO-scale$s.txt taskset -c 8,9,10,11 nice -n 19 ionice -c3 \
    .venv-gpu/bin/python3 -u lens/scripts/train_scan9.py 2>&1 | tee -a /dev/null
  rc=$?
  if [ "$rc" -ne 0 ]; then echo "ARM FAILED scale=$s rc=$rc (log lens/runs/ORTHO-scale$s.txt)" >> lens/runs/ORTHO-RUNS.txt; fi
done
echo "ORTHO RUNS COMPLETE" >> lens/runs/ORTHO-RUNS.txt
