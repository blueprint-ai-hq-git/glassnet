#!/bin/bash
# THE TOKEN-SPACE MEMORY BANK vs NO BANK, trained jointly from step 0 on the real chat corpus.
#
# He asked for memory built inside the model and trained WHILE it trains, holding data the model can read and we can read in
# words. lens/tokmem.py is that bank; lens/train_tokmem.py backpropagates through model and bank in one hand-written pass.
# Both finite-difference gates pass (module 2.145e-10, joint path re-checked this run).
#
# THE CONTROL IS K=0 - the identical trainer with the bank skipped entirely. Matching parameter count is NOT the same test here
# (the bank adds ~200k params), so the honest statement will be "with a bank vs without one", and the parameter difference gets
# reported rather than hidden.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN:
#   P1 both arms learn: held-out next-token accuracy well above the 14.70% the trivial same-window constant scores
#   P2 the bank arm's held-out accuracy is within 1 point of the control - a small bank should not hurt language modelling
#   P3 the slots hold DIFFERENT words from each other (the write is content-addressed now, so identical slots would mean the fix failed)
# FALSIFIER: if the bank arm falls more than 2 points below the control, the bank is costing language ability and is not yet worth
#   carrying; if all slots decode to the same word, the symmetry defect is back and the design is wrong.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
STEPS=${STEPS:-600}
echo "=== token-space bank vs no-bank, $(date '+%F %T') | steps=$STEPS ===" | tee lens/runs/TOKMEM-ARMS.txt
env -u PYTHONPATH -u PYTHONHOME K=16 STEPS="$STEPS" BATCH=16 SEED=0 CK_PREFIX=tokmem16 LOG=lens/runs/TOKMEM16.txt \
  EVAL_CHUNKS=104 taskset -c 6 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/scripts/train_tokmem_chat.py > lens/runs/chain_tokmem16.out 2>&1 &
env -u PYTHONPATH -u PYTHONHOME K=0  STEPS="$STEPS" BATCH=16 SEED=0 CK_PREFIX=tokmem0  LOG=lens/runs/TOKMEM0.txt \
  EVAL_CHUNKS=104 taskset -c 7 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/scripts/train_tokmem_chat.py > lens/runs/chain_tokmem0.out 2>&1 &
wait
echo "--- bank arm ---" | tee -a lens/runs/TOKMEM-ARMS.txt
grep -E 'HELD-OUT|slot ' lens/runs/TOKMEM16.txt | tail -20 | tee -a lens/runs/TOKMEM-ARMS.txt
echo "--- no-bank control ---" | tee -a lens/runs/TOKMEM-ARMS.txt
grep -E 'HELD-OUT' lens/runs/TOKMEM0.txt | tail -2 | tee -a lens/runs/TOKMEM-ARMS.txt
echo "TOKMEM-ARMS COMPLETE" | tee -a lens/runs/TOKMEM-ARMS.txt
