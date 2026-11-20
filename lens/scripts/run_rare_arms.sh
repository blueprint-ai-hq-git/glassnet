#!/bin/bash
# THE TRAINING METHOD TEST: does a rarity-weighted loss beat plain next-token loss at matched size?
#
# WHY THIS AND NOT THE RL METHOD. PLAN item 4 records that our custom RL method is BUILT AND LOSES (19.95 +/- 1.11 against supervised 28.06 +/- 2.21,
# verifier-only carry acc_gen 0.00 in 9/9) and that re-running it unchanged is pointless. So the training method has to be a different idea that follows
# from a measured failure. The measured failure is that the model is blind to infrequent tokens: the rare band scored 0 of 8,727 recalls, and 11,002 of
# the 12,002 vocabulary entries sit beyond rank 1,000 while occupying 14.41% of all training positions. Plain next-token loss spends capacity where the
# mass is, so that 14% is written off. This arm reweights each scored position by inverse frequency.
#
# ONE VARIABLE CHANGES: RARE_W (the exponent). 0 = plain, 1 = sqrt-ish inverse frequency, 2 = full inverse frequency. Everything else is identical:
# same seed, same data order (the sampler is seeded and each arm starts fresh), same steps, same params, same radius/decay/readout norm.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN (scored on tools/eval_next_bands.py at 1040 windows):
#   P1 the weighted arms gain >= 3 points on the tail band (rank > 2000) and on ranks 501-2000, against the plain arm
#   P2 they lose <= 3 points on the top-20 band (the price of moving capacity)
#   P3 overall next-token accuracy falls by <= 2 points - a larger fall makes the method unusable for a talking model
# FALSIFIER: if the tail band does not improve (<= +1 point), the weighting does not actually change rare-token behaviour and the method is dead.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
STEPS=${STEPS:-2500}
run_arm () {
  local w="$1" cores="$2"
  local out="lens/runs/RARE-${w}.txt"
  : > "$out"
  env -u PYTHONPATH -u PYTHONHOME CK_PREFIX=rare${w} BATCH=32 STEPS="$STEPS" TGT_DELAY=0 RARE_W="$w" \
    LR0=0.03 TARGET_RADIUS=0.9 DEC_LAMBDA=0.5 READOUT_NORM=1 EVAL_CHUNKS=104 SEED=0 \
    LOG="$out" taskset -c "$cores" nice -n 19 ionice -c3 \
    .venv-gpu/bin/python3 -u lens/scripts/train_scan9.py 2>&1 | grep -E 'TRAINING METHOD|RUN start|step (1250|2500)/2500|HELD-OUT' | tail -6
  echo "--- grading $(echo $?) : rare${w} ---" >> "$out"
  env -u PYTHONPATH -u PYTHONHOME EVAL_CHUNKS=1040 nice -n 19 ionice -c3 taskset -c "${cores%%,*}" \
    .venv-gpu/bin/python3 -u tools/eval_next_bands.py "lens/runs/chat/rare${w}_ep${STEPS}.npz" 2>&1 | tail -3 | tee -a "$out"
  echo "RARE-${w} COMPLETE" >> "$out"
}
echo "=== rarity-weighted training method, $(date '+%F %T') | steps=$STEPS ===" | tee lens/runs/RARE-ARMS.txt
run_arm 0 0,1 >  lens/runs/chain_rare0.out 2>&1 &
run_arm 1 2,3 >  lens/runs/chain_rare1.out 2>&1 &
run_arm 2 4,5 >  lens/runs/chain_rare2.out 2>&1 &
wait
echo "--- all three arms finished, side by side ---" | tee -a lens/runs/RARE-ARMS.txt
for w in 0 1 2; do grep -E 'rare|checkpoint|top20|^rare' lens/runs/RARE-${w}.txt 2>/dev/null | tail -2 | tee -a lens/runs/RARE-ARMS.txt; done
echo "RARE-ARMS COMPLETE" | tee -a lens/runs/RARE-ARMS.txt
