#!/bin/bash
# THE DECIDING TEST: is the window bank's +0.50 points real, or one seed's noise?
#
# Seed 0 gave winoff 14.75% vs winon 15.25% = +0.50, exactly the pre-registered bar and inside the instrument's noise. One seed cannot
# separate +0.50 from 0. This runs seeds 1 and 2 with BOTH arms per seed, so there are three PAIRED deltas (same seed, same data order,
# only the window differs) and the statistic is the mean paired delta, not a comparison of arm means.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN:
#   P1 the mean paired delta across three seeds stays within +/-0.5 points of seed 0's +0.50, i.e. no dramatic reversal
#   P2 all three paired deltas share the same SIGN. Three of three the same way is weak evidence; two of three is none.
#   P3 every arm still holds K distinct real words at the end (the readability never regresses)
# FALSIFIER: mean paired delta <= 0, or mixed signs across seeds. Either one means seed 0's +0.50 was noise, and the honest conclusion is
#   that a 1.68M model at 3000 steps cannot demonstrate a memory benefit.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
STEPS=${STEPS:-3000}
echo "=== window vs control, seeds 1 and 2, $STEPS steps, $(date '+%F %T') ===" | tee lens/runs/WINSEEDS.txt
lane () {
  local seed="$1" cores="$2"
  for spec in "0:off" "8:on"; do
    local k="${spec%%:*}" tag="${spec##*:}"
    local name="s${seed}${tag}"
    local out="lens/runs/WINS-${name}.txt"; : > "$out"
    env -u PYTHONPATH -u PYTHONHOME BANK_IMPL=window K="$k" TIE=1 STEPS="$STEPS" BATCH=16 SEED="$seed" \
      CK_PREFIX="$name" LOG="$out" EVAL_CHUNKS=104 taskset -c "$cores" nice -n 19 ionice -c3 \
      .venv-gpu/bin/python3 -u lens/scripts/train_tokmem_chat.py > "lens/runs/chain_wins_${name}.out" 2>&1
  done
}
lane 1 6,7 &
lane 2 8,9 &
wait
echo "--- paired deltas (same seed, only the window differs) ---" | tee -a lens/runs/WINSEEDS.txt
echo "seed 0 (already measured): off 14.75%  on 15.25%  delta +0.50" | tee -a lens/runs/WINSEEDS.txt
for s in 1 2; do
  off=$(grep -oE 'acc [0-9.]+%' "lens/runs/WINS-s${s}off.txt" | tail -1 | tr -d 'acc %')
  on=$(grep -oE 'acc [0-9.]+%' "lens/runs/WINS-s${s}on.txt" | tail -1 | tr -d 'acc %')
  echo "seed $s: off ${off}%  on ${on}%  delta $(python3 -c "print('%+.2f' % (float('${on}')-float('${off}')))" 2>/dev/null || echo '?')" | tee -a lens/runs/WINSEEDS.txt
done
grep -h 'window:' lens/runs/WINS-*on.txt 2>/dev/null | tail -2 | tee -a lens/runs/WINSEEDS.txt
echo "WINSEEDS COMPLETE" | tee -a lens/runs/WINSEEDS.txt
