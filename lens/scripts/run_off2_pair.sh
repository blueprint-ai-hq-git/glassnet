#!/bin/bash
# OFFSET-2 PAIR: does the readable memory bank pay off when the target actually REQUIRES memory?
#
# WHY THIS AND NOTHING ELSE. Every simple lever is now measured and closed by pre-registration:
#   loss weighting     -> 14.23% vs a 14.47% trivial constant (scored BELOW a frequency table)
#   calibration        -> +0.84 / +0.49 / +0.00, did not replicate on three checkpoints
#   readout shape      -> clean TIE=0 test today: ranks 50-100 0.00% vs 0.22%, every band slightly worse
#   depth              -> 5.68 / 5.08 vs a 6.07% single-layer baseline
# All four changed the STRENGTH or the POST-PROCESSING of learning. None changed WHAT is supervised at each position, which is
# the queue's own next item: "the mechanism should change WHAT is supervised per position while keeping window labels."
#
# The measured reason to expect something here: on the delayed-recall probe, where the target genuinely requires memory, the
# readable bank plus its age key lifted recall 20.61% -> 85.61% over three seeds. On next-token prediction it is worth nothing,
# which may simply mean next-token prediction never needs the window it is given. With the target at offset 2 the immediately
# preceding token is no longer sufficient, so the window has something to sell - or it does not, and that is the answer.
#
# ONE CHANGE BETWEEN THE TWO ARMS: K=8 (readable window bank) vs K=0 (no bank). Everything else identical: TIE=1, seed 0,
# batch 16, 6000 steps, TARGET_OFFSET=2, same data order.
# The loss and its gradient are UNCHANGED from the verified cross-entropy - only which token is supervised moved.
# Verified before launch: 2-step smoke at TARGET_OFFSET=2 runs and scores, and TARGET_OFFSET=1 is unaffected (no regression).
#
# PREDICTIONS, WRITTEN BEFORE THE RUN:
#   P1 the bank arm beats the no-bank arm by at least +1.0 point overall  (the bank's last fair chance to show value)
#   P2 both arms beat their own matched constant by more than 0 points    (they trained at all)
# FALSIFIER: the bank arm is at most 0.5 points above the no-bank arm -> the readable window bank is worth nothing even when the
#   task requires memory, and the memory line closes permanently rather than only at offset 1.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
STEPS=${STEPS:-6000}
echo "=== offset-2 pair: K=8 bank vs K=0 no-bank, $STEPS steps each, $(date '+%F %T') ===" | tee lens/runs/OFF2-PAIR.txt
for SPEC in "off2bank:8" "off2nobank:0"; do
  NAME=${SPEC%%:*}; KK=${SPEC##*:}
  echo "--- $NAME (K=$KK) ---" | tee -a lens/runs/OFF2-PAIR.txt
  env -u PYTHONPATH -u PYTHONHOME BANK_IMPL=window K="$KK" TIE=1 STEPS="$STEPS" BATCH=16 SEED=0 \
    TARGET_OFFSET=2 CK_PREFIX="$NAME" LOG="lens/runs/${NAME}.txt" EVAL_CHUNKS=104 \
    taskset -c 6,7 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/scripts/train_tokmem_chat.py \
    >> "lens/runs/chain_${NAME}.out" 2>&1
  RC=$?
  echo "  trainer rc=$RC" | tee -a lens/runs/OFF2-PAIR.txt
  if [ "$RC" -ne 0 ]; then echo "  $NAME FAILED (rc=$RC) - stopping the pair" | tee -a lens/runs/OFF2-PAIR.txt; exit 1; fi
  grep -E 'HELD-OUT' "lens/runs/${NAME}.txt" | tail -2 | tee -a lens/runs/OFF2-PAIR.txt
done
echo "--- PAIRED COMPARISON (P1) ---" | tee -a lens/runs/OFF2-PAIR.txt
A=$(grep -E 'HELD-OUT loss' lens/runs/off2bank.txt | tail -1 | sed -E 's/.*acc ([0-9.]+)%.*/\1/')
B=$(grep -E 'HELD-OUT loss' lens/runs/off2nobank.txt | tail -1 | sed -E 's/.*acc ([0-9.]+)%.*/\1/')
echo "  bank(K=8) $A%  vs  no-bank(K=0) $B%  -> delta $(awk -v a=$A -v b=$B 'BEGIN{printf "%+.2f", a-b}')" | tee -a lens/runs/OFF2-PAIR.txt
awk -v a=$A -v b=$B 'BEGIN{
  d=a-b;
  if (d>=1.0) print "  P1 MET (>= +1.0) -> the readable bank pays off when the target requires memory";
  else if (d>0.5) print "  P1 PARTIAL (between +0.5 and +1.0) -> not enough to claim";
  else print "  P1 NOT MET and FALSIFIER FIRED -> the bank is worth nothing even when the task needs it; memory line closes permanently";
}' | tee -a lens/runs/OFF2-PAIR.txt
echo "OFF2-PAIR COMPLETE" | tee -a lens/runs/OFF2-PAIR.txt
