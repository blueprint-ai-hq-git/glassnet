#!/bin/bash
# UNTIED6K - the clean one-change test the rank-boost falsifier sent us to.
#
# WHY: boosting the loss for rare targets failed on all three predictions (mid band -8.26, top-20 -11.59, and it scored BELOW the trivial constant at
# 14.23% vs 14.47%), which by pre-registration means the limiter is the READOUT, not the loss. Then the untied 6000-step checkpoint scan12 showed the
# first tail movement ever measured (ranks 50-100 0.22% -> 2.66%, 100-250 0.00% -> 0.29%, top-20 +5.80, default rate -24.17) - but scan12 also has
# ~2.8x the parameters and a different rarity setting, so it cannot attribute the gain to the readout.
#
# THIS ARM IS THAT ATTRIBUTION TEST: win6kon's EXACT config with TIE=0 and NOTHING else changed (K=8, seed 0, batch 16, 6000 steps, no rank boost).
# The parameter difference is real and is stated, not hidden: the untied answer table is 12002x256 against the tied bottleneck's 256x128.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN:
#   P1 ranks 50-100 accuracy above the tied baseline 0.22%   (capacity reaches the first rare band)
#   P2 top-20 accuracy not below 35.81%                      (the tail must not be bought with the head)
#   P3 overall <unk>-excluded at or above 21.88% on the trainer's own line (no more than 1 point below the tied control's 22.88%)
# FALSIFIER: ranks 50-100 at or below 0.22% -> the scan12 result was its config and parameter count, not the readout; capacity is not the lever either,
#   and this line closes rather than being refined again.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
STEPS=${STEPS:-6000}
echo "=== untied6k: TIE=0 only change vs win6kon, $STEPS steps, $(date '+%F %T') ===" | tee lens/runs/UNTIED6K.txt
env -u PYTHONPATH -u PYTHONHOME BANK_IMPL=window K=8 TIE=0 STEPS="$STEPS" BATCH=16 SEED=0 \
  CK_PREFIX=untied6k LOG=lens/runs/UNTIED6K-arm.txt EVAL_CHUNKS=104 \
  taskset -c 6,7 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/scripts/train_tokmem_chat.py >> lens/runs/chain_untied6k.out 2>&1
RC=$?
echo "trainer rc=$RC" | tee -a lens/runs/UNTIED6K.txt
[ "$RC" -ne 0 ] && { echo "UNTIED6K FAILED (rc=$RC)" | tee -a lens/runs/UNTIED6K.txt; exit 1; }
echo "--- trainer line vs the paired tied control ---" | tee -a lens/runs/UNTIED6K.txt
grep -E 'HELD-OUT' lens/runs/UNTIED6K-arm.txt | tail -2 | tee -a lens/runs/UNTIED6K.txt
grep -E 'HELD-OUT' lens/runs/WIN6K-on.txt | tail -1 | tee -a lens/runs/UNTIED6K.txt
echo "--- sub-band split: untied vs tied (P1/P2) ---" | tee -a lens/runs/UNTIED6K.txt
for ck in win6kon_K8_ep${STEPS} untied6k_K8_ep${STEPS}; do
  if [ -f "lens/runs/chat/${ck}.npz" ]; then
    echo "[$ck]" | tee -a lens/runs/UNTIED6K.txt
    env -u PYTHONPATH -u PYTHONHOME NWIN=104 nice -n 19 ionice -c3 taskset -c 8,9 \
      .venv-gpu/bin/python3 -u tools/midband_split.py "lens/runs/chat/${ck}.npz" 2>&1 | grep -E 'sub-band|^    [0-9]|r21-500|top-20 accuracy' | tee -a lens/runs/UNTIED6K.txt
  else
    echo "[$ck] MISSING - cannot compare" | tee -a lens/runs/UNTIED6K.txt
  fi
done
echo "UNTIED6K COMPLETE" | tee -a lens/runs/UNTIED6K.txt
