#!/bin/bash
# RESUME the symmetry-break arm after the machine rebooted at step 3650.
#
# The reboot killed glassnet-memchansym mid-run. Nothing was lost: checkpoints at step 3250 and 3500 survived, so this continues from 3500 for the remaining 1000 steps.
# This is the first REAL use of the resume path for an interrupted long run - the feature the standing requirement "one switch to stop and start that loses nothing" asks for.
#
# THE LR SCHEDULE MUST NOT SILENTLY RE-WARM. The original arm decayed 0.03 -> 0.003 across 1500 steps, so at step 3501 it would have been at 0.0210. Resuming with the default LR0=0.03
# would have restarted the decay at full strength - a different experiment. LR0=0.021 recreates the original curve; the only deviation is the endpoint, 0.0021 instead of 0.0030.
#
# MEASURED before the reboot (lens/runs/MEMCHAN-SYM.txt): P1 MET - 8 distinct decays, max-min 0.049954 against the 0.005 bar, where the symmetric bank was bit-identical.
# At step 3250 the memory probe read 1.512% (symmetry-broken) vs 1.550% (symmetric), held-out identical at 20.63% - no memory benefit yet at that point.
# P2 (k=16 > 1.605%) and P3 (no accuracy cost) are decided at step 4500.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
OUT=lens/runs/MEMCHAN-SYM-RESUME.txt
: > "$OUT"
env -u PYTHONPATH -u PYTHONHOME CK_PREFIX=mem8sym_r090 BATCH=32 STEPS=1000 LR0=0.021 TARGET_RADIUS=0.9 DEC_LAMBDA=0.5 \
  READOUT_NORM=1 EVAL_CHUNKS=104 RESUME=lens/runs/chat/mem8sym_r090_ep3500.npz MEM_SLOTS=8 MEM_SYM=1 \
  LOG="$OUT" taskset -c 0,1,2,3 nice -n 19 ionice -c3 \
  .venv-gpu/bin/python3 -u lens/scripts/train_scan9.py 2>&1 | tail -40
echo "MEMCHAN-SYM-RESUME COMPLETE" | tee -a "$OUT"
