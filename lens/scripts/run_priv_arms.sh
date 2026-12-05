#!/bin/bash
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"   # resolved from this file, no machine path
# THE PRIVATE COPY PATH (2026-11-13 13:35) - the successor to freezing, and the only version that should not trade.
#
# MEASURED BASELINE (docs/COPY-FREEZE-SEEDS5.md, 5 seeds, paired):
#   keep_scoped (copy path frozen on language batches)   held-out copy 75.97 +/- 2.72   language 15.56 +/- 0.20
#   keep_none   (nothing frozen)                         held-out copy 74.02 +/- 2.52   language 16.30 +/- 0.28
# So freezing buys +1.98 points of copy and costs -0.73 of language. The cost exists because language is then FORBIDDEN from
# updating the pointer matrices.
#
# THIS ARM: the copy path gets its OWN copies of ptrW/Wq/Wk, used only on copy batches (lens/model.py: enable_private_pointer,
# forward() picks them only when use_priv is set). Language batches use and update the shared ones as normal, so language is never
# forbidden anything, and the copy path still learns from copy batches.
#
# MECHANISM ALREADY VERIFIED before this run: after 80 language-only batches the private tensors show max abs drift 0.000e+00
# while shared ptrW/Wq/Wk moved (5.52e-03 / 3.88e-03 / 4.06e-03). So language genuinely cannot touch them.
#
# PREDICTION, WRITTEN BEFORE THE RUN: priv_copy reaches held-out copy >= 74 (matching keep_none and closing most of the gap to
# keep_scoped's 75.97) AND language >= 16.1 (i.e. statistically indistinguishable from keep_none's 16.30, so NO language cost).
# FALSIFIER: if language falls below 15.8 the private path still costs language and the trade has not been removed; if held-out copy
# falls below 72 the protection does not work at all (the pointer was not where copy lived).
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
mkdir -p logs/priv
# wait for the previous arm to finish so the numbers are not measured under contention
# WAIT ON THE TRAINER, NOT THE UNIT. A glassnet-* unit stays "active" while its chain waits for the agent to
# finish, so waiting on the unit deadlocked the private-path arms for 25 minutes on 2026-11-13 until the finished
# keep3 unit was stopped by hand. The trainer process is the thing that actually matters.
while pgrep -f "train_copy_task.py" > /dev/null; do sleep 20; done
RUN="taskset -c 2 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/scripts/train_copy_task.py"
COMMON="--steps 4000 --batch 128 --corpus-frac 0.5 --ckpt-from lens/runs/chat/early_s0_ep1000.npz --eval-every 500 --device gpu --private-copy"
for S in 0 1 2; do
  $RUN $COMMON --seed $S --out priv_copy_s$S > logs/priv/priv_s$S.log 2>&1
  echo "priv s$S rc=$?"
done
echo "PRIV-ARMS COMPLETE"
