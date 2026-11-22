#!/bin/bash
# DRIFT GUARD: re-run the three gates that define the readable layer and the library, and record the numbers again.
#
# WHY: the readable-layer verdicts (concept route 5.5-18%, fitted readout 24.0%) are now the project's load-bearing negative results.
# A negative result that is never re-checked silently becomes folklore. This re-runs the same three scripts and writes a dated record,
# so any drift shows up as a changed number instead of a remembered one. Cheap: about 30 seconds, no training.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
OUT="lens/runs/GATE-RECHECK-$(date +%Y%m%d-%H%M).txt"
{
  echo "=== gate re-check $(date '+%F %T') ==="
  echo
  echo "--- 1. the library and explain() (7 checks) ---"
  env -u PYTHONPATH -u PYTHONHOME PYTHONPATH=. nice -n 19 ionice -c3 taskset -c 6,7 \
    .venv-gpu/bin/python3 -u lens/verify_library.py 2>&1 | grep -E 'trained:|held-out|explain\(\) returned|worst parameter|safetensors:|gguf:|legacy checkpoint|OUTCOME'
  echo
  echo "--- 2. does the readable route produce the answer? ---"
  env -u PYTHONPATH -u PYTHONHOME PYTHONPATH=. nice -n 19 ionice -c3 taskset -c 6,7 \
    .venv-gpu/bin/python3 -u tools/direct_ablation.py 2>&1 | grep -E 'best.npz|RESULT concept|OUTCOME'
  echo
  echo "--- 3. does the concept layer contain the answer? ---"
  env -u PYTHONPATH -u PYTHONHOME PYTHONPATH=. nice -n 19 ionice -c3 taskset -c 6,7 \
    .venv-gpu/bin/python3 -u tools/concept_holds_answer.py 2>&1 | grep -E 'agrees with its own answer|fitted linear readout|RESULT fitted|OUTCOME'
  echo
  echo "GATE-RECHECK COMPLETE"
} | tee "$OUT"
cp "$OUT" lens/runs/GATE-RECHECK-DONE
