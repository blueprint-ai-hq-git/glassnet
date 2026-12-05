#!/bin/bash
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"   # resolved from this file, no machine path
# THE MEMORY TEST AT A QUALIFYING BUDGET - the first one that will not be thrown away.
#
# The denominator correction showed no arm before 6000 steps beats the trivial constant, so every memory comparison so far tested an under-trained model.
# The 6000-step base was re-scored on the matched protocol: model 24.54% (<unk>-excluded) against a constant of 13.14%, so it BEATS trivial by 11.40
# points. 6000 steps is therefore the lowest budget in this project where a mechanism test has headroom to show anything.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN:
#   P1 BOTH arms beat the matched constant (13.14% <unk>-excluded) - if not, the budget is still too low and I will say so instead of interpreting the delta
#   P2 the window arm beats the control by >= 0.5 points on the trainer's own 104-window line (the statistic my earlier arms used)
#   P3 the independent re-score of both final checkpoints reproduces P2's SIGN - a delta that only exists on one instrument is not a delta
#   P4 the window holds K distinct real words at the end
# FALSIFIER: both arms beat the constant AND the window is not >= 0.5 above control on BOTH instruments -> the readable window buys nothing when the
#   model is capable, and the memory line is dead on measurement.
set -uo pipefail
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
STEPS=${STEPS:-6000}
echo "=== window vs control at $STEPS steps (qualifying budget), $(date '+%F %T') ===" | tee lens/runs/WIN6K.txt
lane () {
  local k="$1" tag="$2" cores="$3"
  local out="lens/runs/WIN6K-${tag}.txt"; : > "$out"
  env -u PYTHONPATH -u PYTHONHOME BANK_IMPL=window K="$k" TIE=1 STEPS="$STEPS" BATCH=16 SEED=0 \
    CK_PREFIX="win6k${tag}" LOG="$out" EVAL_CHUNKS=104 taskset -c "$cores" nice -n 19 ionice -c3 \
    .venv-gpu/bin/python3 -u lens/scripts/train_tokmem_chat.py >> "lens/runs/chain_win6k_${tag}.out" 2>&1
}
lane 0 off 6,7 &
lane 8 on  8,9 &
wait
echo "--- trainer line ---" | tee -a lens/runs/WIN6K.txt
for t in off on; do printf '%-4s ' "$t"; grep -E 'HELD-OUT' "lens/runs/WIN6K-${t}.txt" | tail -1 | tee -a lens/runs/WIN6K.txt; done
echo "--- independent re-score, matched protocol (P3) ---" | tee -a lens/runs/WIN6K.txt
env -u PYTHONPATH -u PYTHONHOME DRAW_SEED=4242 EVAL_CHUNKS=104 nice -n 19 ionice -c3 taskset -c 6,7 \
  .venv-gpu/bin/python3 -u tools/eval_any.py lens/runs/chat/win6koff_K0_ep${STEPS}.npz lens/runs/chat/win6kon_K8_ep${STEPS}.npz 2>&1 | tee -a lens/runs/WIN6K.txt
grep -h 'window:' lens/runs/WIN6K-on.txt 2>/dev/null | tail -1 | tee -a lens/runs/WIN6K.txt
echo "WIN6K COMPLETE" | tee -a lens/runs/WIN6K.txt
