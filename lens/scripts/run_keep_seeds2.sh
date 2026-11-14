#!/bin/bash
# MORE SEEDS FOR THE BEST COPY RESULT (2026-11-13 14:05)
#
# MEASURED (docs/COPY-KEEP-LEARNING.md): freezing the copy path ONLY on language batches, so it keeps learning from copy batches,
# gave held-out copy 77.3 +/- 1.4 against 75.2 +/- 1.1 with no freeze - but the +2.1-point gain is about two standard errors on three
# seeds, which I recorded as SUGGESTIVE, NOT DECISIVE. More seeds is the cheapest way to settle it, and the arms are already written.
#
# THESE ARMS: seeds 3 and 4 for both keep_scoped and keep_none, identical settings (mixed 50/50 stream, 4000 steps, from
# early_s0_ep1000). Combined with the existing seeds 0-2 that gives 5 seeds per arm.
#
# PREDICTION, WRITTEN BEFORE THE RUN: on the 5-seed mean, keep_scoped stays above keep_none by >= 1.5 points on late held-out copy
# and its own spread does not swallow the difference. FALSIFIER: if the gap falls below 1.0 point once five seeds are in, the +2.1
# from three seeds was noise and docs/COPY-KEEP-LEARNING.md gets corrected rather than quoted.
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
mkdir -p logs/keep2
RUN="taskset -c 2 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/scripts/train_copy_task.py"
COMMON="--steps 4000 --batch 128 --corpus-frac 0.5 --ckpt-from lens/runs/chat/early_s0_ep1000.npz --eval-every 500 --device gpu"
for S in 3 4; do
  $RUN $COMMON --freeze-pointer --freeze-extra concept.W --freeze-scope corpus --seed $S --out keep_scoped_s$S \
      > logs/keep2/keep_scoped_s$S.log 2>&1
  echo "scoped s$S rc=$?"
  $RUN $COMMON --seed $S --out keep_none_s$S > logs/keep2/keep_none_s$S.log 2>&1
  echo "none s$S rc=$?"
done
echo "KEEP-SEEDS2 COMPLETE"
