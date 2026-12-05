#!/bin/bash
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"   # resolved from this file, no machine path
# WHICH FROZEN TENSOR ACTUALLY BUYS THE COPY PROTECTION? (2026-11-13 13:50)
#
# MEASURED, all paired, same seeds, same 4000-step mixed stream from early_s0_ep1000:
#   nothing frozen            held-out copy 74.02   language 16.30
#   frozen: ptrW,Wq,Wk,concept.W   held-out copy 75.97   language 15.56    (+1.98 copy for -0.73 language)
#   own pointer parameters     held-out copy 74.33   language 12.86         (worse on both counts, dropped)
#
# The earlier mean-ablation on the copy checkpoint is the reason to expect a cheaper option: removing concept.W cost HELD-OUT copy
# 15.0 points while changing taught words by +1.0, whereas removing the pointer matrices destroyed everything. So concept.W may be
# carrying most of the protection on its own - and if so, freezing ONE tensor instead of four should keep the +2 and cost less
# language.
#
# ARMS (3 seeds each, identical otherwise; the all-four and none arms already exist and are reused as references):
#   freeze_concept  --freeze-extra concept.W --freeze-scope corpus   (one tensor)
#   freeze_ptr      --freeze-pointer --freeze-scope corpus           (ptrW, Wq, Wk; no concept.W)
#
# PREDICTION, WRITTEN BEFORE THE RUN: freeze_concept holds held-out copy >= 75 (at least 75% of the full freeze's +1.98 gain) with a
# language cost no worse than -0.45 points (against the full freeze's -0.73). freeze_ptr holds >= 75 too, but if only ONE of them
# does, that tensor is the whole mechanism and the paper trail should say so.
# FALSIFIER: if neither single arm reaches 75, the protection needs the combination and the four-tensor freeze stays as the only
# working configuration.
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
mkdir -p logs/sub
# wait on the TRAINER, not on a systemd unit (a unit stays active while its chain waits for the agent - that cost 25 minutes today)
while pgrep -f "train_copy_task.py" > /dev/null; do sleep 15; done
RUN="taskset -c 2 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/scripts/train_copy_task.py"
COMMON="--steps 4000 --batch 128 --corpus-frac 0.5 --ckpt-from lens/runs/chat/early_s0_ep1000.npz --eval-every 500 --device gpu"
for S in 0 1 2; do
  $RUN $COMMON --freeze-extra concept.W --freeze-scope corpus --seed $S --out sub_concept_s$S > logs/sub/concept_s$S.log 2>&1
  echo "concept s$S rc=$?"
  $RUN $COMMON --freeze-pointer --freeze-scope corpus --seed $S --out sub_ptr_s$S > logs/sub/ptr_s$S.log 2>&1
  echo "ptr s$S rc=$?"
done
echo "SUBSET ARMS COMPLETE"
