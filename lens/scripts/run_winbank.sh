#!/bin/bash
# DOES THE READABLE WINDOW BANK ACTUALLY HELP? First real memory test of the rebuilt design.
#
# The previous bank FAILED and was published as failed: +0.06 points over its control, all 16 slots decoding to the same word,
# "effective distinct slots 1.3 of 16". lens/winmem.py replaces it with a window of real tokens: slot j holds exactly one token's
# embedding, replaced wholly, so it cannot collapse. Its gradient is finite-difference certified at 4.334e-10 and the batched path
# is equivalent to the certified one at 1e-16.
#
# K=0 is the control: the identical trainer with the window skipped. The window adds 3 tensors (Wq, Wk, Wo) of 65,536 + 32,768
# params, so this is NOT a matched-parameter test and the difference is reported rather than hidden.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN:
#   P1 both arms clear the 14.70% trivial same-window constant, as every 600-step arm with this trainer has not - so if NEITHER
#      clears it, the budget is too small for any conclusion about memory and that is the finding
#   P2 the window arm beats the control by >= 0.5 points overall - the window gives the model direct access to the last K tokens,
#      which is exactly what a 2-token effective context lacks
#   P3 the window at the end of training holds K DISTINCT real words (no 'management' collapse)
# FALSIFIER: if the window arm is not at least 0.5 points ABOVE the control, the window buys nothing measurable at this budget and
#   the memory line stops being built and starts being diagnosed.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
STEPS=${STEPS:-1200}
for spec in "0:winoff" "8:winon"; do
  k="${spec%%:*}"; name="${spec##*:}"
  echo "=== $name K=$k $(date '+%F %T') steps=$STEPS ==="
  env -u PYTHONPATH -u PYTHONHOME BANK_IMPL=window K="$k" TIE=1 STEPS="$STEPS" BATCH=16 SEED=0 CK_PREFIX="$name" \
    LOG="lens/runs/WIN-${name}.txt" EVAL_CHUNKS=104 nice -n 19 ionice -c3 taskset -c 2,3 \
    .venv-gpu/bin/python3 -u lens/scripts/train_tokmem_chat.py 2>&1 | grep -E 'RUN start|step [0-9]+/1200|HELD-OUT|window:' | tail -6
done
echo "--- side by side ---"
for n in winoff winon; do printf '%-7s ' "$n"; grep -E 'HELD-OUT' "lens/runs/WIN-${n}.txt" | tail -1; done
echo "WINBANK COMPLETE"
