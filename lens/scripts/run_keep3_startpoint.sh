#!/bin/bash
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"   # resolved from this file, no machine path
# DOES THE COPY-FREEZE WIN DEPEND ON ITS STARTING POINT? (2026-11-13 13:25)
#
# MEASURED (docs/COPY-FREEZE-SEEDS5.md): freezing the copy path only on language batches gives +1.98 points of held-out copy
# (paired, 5 of 5 seeds, t = 6.2) from early_s0_ep1000, at a cost of -0.73 language. Every one of those arms started from the SAME
# checkpoint, so the result could be a property of that starting point rather than of the method.
#
# THIS ARM: the identical pair of arms started from early_s0_ep2000 instead (held-out copy 64.3 at that step, already decayed).
# If the effect is a property of the method it must appear again from a different, weaker starting point.
#
# PREDICTION, WRITTEN BEFORE THE RUN: keep_scoped beats keep_none again, paired on seed, by >= 1.0 point on late held-out copy in at
# least 2 of 3 seeds. FALSIFIER: if the paired gap falls below 1.0 point from this starting point, the effect is specific to
# early_s0_ep1000 and docs/COPY-FREEZE-SEEDS5.md must say so instead of presenting it as general.
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
mkdir -p logs/keep3
RUN="taskset -c 2 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/scripts/train_copy_task.py"
COMMON="--steps 4000 --batch 128 --corpus-frac 0.5 --ckpt-from lens/runs/chat/early_s0_ep2000.npz --eval-every 500 --device gpu"
for S in 0 1 2; do
  $RUN $COMMON --freeze-pointer --freeze-extra concept.W --freeze-scope corpus --seed $S --out k2_scoped_s$S \
      > logs/keep3/scoped_s$S.log 2>&1
  echo "scoped s$S rc=$?"
  $RUN $COMMON --seed $S --out k2_none_s$S > logs/keep3/none_s$S.log 2>&1
  echo "none s$S rc=$?"
done
echo "KEEP3 COMPLETE"
