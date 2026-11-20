#!/bin/bash
# THE MEMORY QUESTION, ASKED AT A BUDGET THAT CAN ANSWER IT.
#
# Every memory arm today used 600-1500 steps and every one of them produced a model BELOW the 14.70% per-window constant, so a memory
# mechanism could not have shown a benefit even if it worked. The base models that reach 21.74% needed 6000 steps. This runs the
# window-vs-control comparison at 3000 steps, where this trainer's models clear the constant.
#
# The design that killed the earlier runs is stated so it cannot repeat: BOTH arms must beat 14.70% for the comparison to mean
# anything. If they do not, the result is "still under-trained" and not "memory does not work", and it will be reported that way.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN:
#   P1 both arms clear 14.70% held-out (the per-window constant). If not, this comparison is void and I say so.
#   P2 winon beats winoff by >= 0.5 points overall. This is the memory question, first time fairly asked.
#   P3 the window at the end holds K distinct real words (already established at 1200 steps; re-checked here).
# FALSIFIER: if both arms clear trivial AND the window is not >= 0.5 points above its control, the readable window buys nothing when the
#   model is capable, and the memory line is dead on measurement - not on another hypothesis.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
STEPS=${STEPS:-3000}
echo "=== window vs control at $STEPS steps, $(date '+%F %T') ===" | tee lens/runs/WIN3K.txt
run_arm () {
  local k="$1" name="$2" cores="$3"
  local out="lens/runs/WIN3K-${name}.txt"; : > "$out"
  env -u PYTHONPATH -u PYTHONHOME BANK_IMPL=window K="$k" TIE=1 STEPS="$STEPS" BATCH=16 SEED=0 \
    CK_PREFIX="win3k${name}" LOG="$out" EVAL_CHUNKS=104 taskset -c "$cores" nice -n 19 ionice -c3 \
    .venv-gpu/bin/python3 -u lens/scripts/train_tokmem_chat.py >> lens/runs/chain_win3k_${name}.out 2>&1
  echo "$name COMPLETE" >> "$out"
}
run_arm 0 winoff 6,7 > /dev/null 2>&1 &
run_arm 8 winon  8,9 > /dev/null 2>&1 &
wait
echo "--- side by side ---" | tee -a lens/runs/WIN3K.txt
for n in winoff winon; do printf '%-7s ' "$n"; grep -E 'HELD-OUT' "lens/runs/WIN3K-${n}.txt" | tail -1 | tee -a lens/runs/WIN3K.txt; done
grep -E 'window:' lens/runs/WIN3K-winon.txt | tail -1 | tee -a lens/runs/WIN3K.txt
echo "WIN3K COMPLETE" | tee -a lens/runs/WIN3K.txt
