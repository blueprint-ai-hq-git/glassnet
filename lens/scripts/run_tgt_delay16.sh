#!/bin/bash
# Does adding CROSS-STEP DEMAND to the training objective make the model pass the memory gate?
#
# ESTABLISHED THIS WAKE (tools/delayed_recall_probe.py, probe BPTT certified 6.789e-08):
#   delay 1  bank 100.00%  control 3.12%  |  delay 4  bank 100.00%  control 3.32%   (chance 3.12%)
# The memory bank CAN hold a fact when a task demands it. The gate on real text has still failed after every mechanism fix
# (1.312 -> 1.605 -> 2.214, gate 10). So the remaining hypothesis is DEMAND: ordinary text in a 32-token window never asks for 16-step retention.
#
# THIS ARM creates that demand inside real text with no new data: the target at scored position t becomes tok[t+1-16] instead of tok[t+1].
# ONE variable changed from the shipped readable recipe - the supervision offset. Same corpus, same architecture, same budget, same eval.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN:
#   P1 the k=16 memory probe rises ABOVE 10% (the gate) - demand is the limiter and the bank was never the problem
#   P2 the k=16 probe rises by more than the mechanism fixes delivered (i.e. above 2.214%, even if the 10% gate is missed)
#   P3 the arm's own held-out next-token accuracy is NOT reported as a comparison to any earlier arm, because this arm is not solving
#      next-token prediction. It is printed for completeness only.
# FALSIFIER: k=16 probe at or below 2.214% after this arm -> demand is NOT the limiter either, and the memory line closes with no available
#   lever at this scale. That outcome closes the line rather than opening another.
#
# CHECKPOINT every 250 steps, its own prefix, refuse-to-overwrite guard in the trainer.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
OUT=lens/runs/TGT-DELAY16.txt
: > "$OUT"
env -u PYTHONPATH -u PYTHONHOME CK_PREFIX=td16_r090 BATCH=32 STEPS=1000 TGT_DELAY=16 TARGET_RADIUS=0.9 DEC_LAMBDA=0.5 \
  READOUT_NORM=1 EVAL_CHUNKS=104 RESUME=lens/runs/chat/scan12_r090_6k_ep6000.npz MEM_SLOTS=8 MEM_SYM=1 \
  LOG="$OUT" taskset -c 0,1,2,3 nice -n 19 ionice -c3 \
  .venv-gpu/bin/python3 -u lens/scripts/train_scan9.py 2>&1 | tail -40
echo "TGT-DELAY16 COMPLETE" | tee -a "$OUT"
