#!/bin/bash
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
nice -n 19 ionice -c3 taskset -c 10,11 \
  .venv-gpu/bin/python3 -u exp_meta_vs_memorise.py 2>&1 | tee lens/runs/META-VS-MEMORISE.out
rc=${PIPESTATUS[0]}
echo "METAMEM EXIT=$rc" | tee -a lens/runs/META-VS-MEMORISE.out
[ "$rc" -eq 0 ] && touch lens/runs/META-VS-MEMORISE-DONE
exit "$rc"
