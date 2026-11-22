#!/bin/bash
# STABILITY OF THE DAY'S TWO LOAD-BEARING NEGATIVE RESULTS AT LARGER n (2026-11-22 15:52)
#
# Today proved twice that a result can flip with sample size: the concept margin share read 993.4% at 60 windows and 126.8% at 200, and
# the supply split read 23/22/23 at 60 and 22/20/14 at 200. The negative results that now define the readable layer were measured at 200
# (direct ablation) and 1200 (readout) windows, so they are better anchored - but "better" is not "checked".
#
# This re-runs both with a larger window count and records both numbers side by side. Nothing is decided here; it is a drift and
# stability record, which is what today showed is worth more than another optimistic experiment.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
OUT=lens/runs/NEGATIVE-STABILITY-$(date +%Y%m%d-%H%M).txt
{
  echo "=== stability of the two load-bearing negatives $(date '+%F %T') ==="
  echo
  echo "--- readable route vs direct route (was 5.5-18.0% concept / 65.0-84.5% direct at 200 windows) ---"
  env -u PYTHONPATH -u PYTHONHOME PYTHONPATH=. nice -n 19 ionice -c3 taskset -c 6,7 \
    .venv-gpu/bin/python3 -u tools/direct_ablation.py 2>&1 | grep -E 'best.npz|RESULT concept|OUTCOME'
  echo
  echo "--- nonlinear readout (was NN 10.7%, wide ridge 22.8%, own head 23.2% at 1200 windows) ---"
  env -u PYTHONPATH -u PYTHONHOME PYTHONPATH=. nice -n 19 ionice -c3 taskset -c 6,7 \
    .venv-gpu/bin/python3 -u tools/concept_readout_nonlinear.py 2>&1 | grep -E 'own concept head|nearest neighbour|wider ridge|RESULT best|OUTCOME'
  echo
  echo "NEGATIVE-STABILITY COMPLETE"
} | tee "$OUT"
cp "$OUT" lens/runs/NEGATIVE-STABILITY-DONE
