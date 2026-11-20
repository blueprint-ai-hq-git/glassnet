#!/bin/bash
# RESUME THE RANKS-50+ ARM from its last saved step. It was stopped at step 2125/6000 last night for the shutdown; the last checkpoint is ep2000,
# so 125 steps are re-run - that is the honest cost of a stop, and the intent at this budget is exploratory rather than a final number.
#
# The resume path refuses rather than guessing: no such file -> REFUSED; any missing tensor -> REFUSED with the names; unreadable step -> REFUSED.
# The lr is recomputed from the ABSOLUTE step against the same endpoint, so the schedule follows what an uninterrupted run would have followed.
# Everything else is identical to the original launch, including RANK_BOOST=4 RANK_MIN=50, so this stays one-change-from-control.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
CK=lens/runs/chat/boost50_K8_ep${FROM:-2000}.npz
echo "=== ranks-50+ arm RESUME from $CK, target 6000, $(date '+%F %T') ===" | tee lens/runs/RANK50-resume.txt
if [ ! -f "$CK" ]; then echo "RESUME SKIPPED: no checkpoint $CK" | tee -a lens/runs/RANK50-resume.txt; exit 1; fi
env -u PYTHONPATH -u PYTHONHOME BANK_IMPL=window K=8 TIE=1 STEPS=6000 BATCH=16 SEED=0 \
  RANK_BOOST=4 RANK_MIN=50 CK_PREFIX=boost50 LOG=lens/runs/RANK50-arm-resume.txt EVAL_CHUNKS=104 \
  RESUME="$CK" taskset -c 6,7 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/scripts/train_tokmem_chat.py >> lens/runs/chain_rank50_resume.out 2>&1
RC=$?
echo "trainer rc=$RC" | tee -a lens/runs/RANK50-resume.txt
[ "$RC" -ne 0 ] && { echo "RANK50 RESUME FAILED (rc=$RC)" | tee -a lens/runs/RANK50-resume.txt; exit 1; }
echo "--- trainer line vs the paired control ---" | tee -a lens/runs/RANK50-resume.txt
grep -E 'HELD-OUT' lens/runs/RANK50-arm-resume.txt | tail -2 | tee -a lens/runs/RANK50-resume.txt
grep -E 'HELD-OUT' lens/runs/WIN6K-on.txt | tail -1 | tee -a lens/runs/RANK50-resume.txt
echo "--- sub-band split, boost arm vs control (P1/P2) ---" | tee -a lens/runs/RANK50-resume.txt
for ck in win6kon_K8_ep6000 boost50_K8_ep6000; do
  if [ -f "lens/runs/chat/${ck}.npz" ]; then
    echo "[$ck]" | tee -a lens/runs/RANK50-resume.txt
    env -u PYTHONPATH -u PYTHONHOME NWIN=104 nice -n 19 ionice -c3 taskset -c 6,7 \
      .venv-gpu/bin/python3 -u tools/midband_split.py "lens/runs/chat/${ck}.npz" 2>&1 | grep -E 'sub-band|^    [0-9]|r21-500 accuracy' | tee -a lens/runs/RANK50-resume.txt
  else
    echo "[$ck] MISSING - cannot compare" | tee -a lens/runs/RANK50-resume.txt
  fi
done
echo "RANK50-RESUME COMPLETE" | tee -a lens/runs/RANK50-resume.txt
