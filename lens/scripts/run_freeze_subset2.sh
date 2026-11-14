#!/bin/bash
# FIVING UP THE SHIP CONFIGURATION (2026-11-13 14:05)
#
# MEASURED (docs/COPY-FREEZE-SUBSET.md, paired on seed): freezing only ptrW/Wq/Wk on language batches gives +2.07 points of
# held-out copy (t = 3.9, 3 of 3 seeds) for -0.79 language, and freezing concept.W alone does NOTHING (+0.10, t = 1.7). Three seeds
# is on the thin side for a ship number, so this adds seeds 3 and 4 to the pointer-only arm and to the unfrozen arm it is paired
# against. Five seeds each then, same as the full-freeze result it replaces.
#
# PREDICTION, WRITTEN BEFORE THE RUN: on 5 seeds the pointer-only arm keeps a paired copy gain >= 1.5 points with >= 4 of 5 seeds
# positive, and a language cost between -0.5 and -1.1. FALSIFIER: if the paired gain falls below 1.0 with 5 seeds, the +2.07 was
# seed luck and the ship number reverts to the full freeze (+1.95, 5 seeds, t = 6.2).
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
mkdir -p logs/sub2
while pgrep -f "train_copy_task.py" > /dev/null; do sleep 15; done
RUN="taskset -c 2 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/scripts/train_copy_task.py"
COMMON="--steps 4000 --batch 128 --corpus-frac 0.5 --ckpt-from lens/runs/chat/early_s0_ep1000.npz --eval-every 500 --device gpu"
for S in 3 4; do
  $RUN $COMMON --freeze-pointer --freeze-scope corpus --seed $S --out sub_ptr_s$S > logs/sub2/ptr_s$S.log 2>&1
  echo "ptr s$S rc=$?"
  $RUN $COMMON --seed $S --out none_ref_s$S > logs/sub2/none_s$S.log 2>&1
  echo "none s$S rc=$?"
done
echo "SUBSET2 COMPLETE"
