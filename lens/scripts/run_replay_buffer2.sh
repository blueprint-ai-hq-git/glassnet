#!/bin/bash
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
nice -n 19 ionice -c3 taskset -c 10,11 \
  .venv-gpu/bin/python3 -u exp_replay_buffer2.py 2>&1 | tee lens/runs/REPLAY-BUFFER2.out
rc=${PIPESTATUS[0]}
echo "REPLAYBUF2 EXIT=$rc" | tee -a lens/runs/REPLAY-BUFFER2.out
[ "$rc" -eq 0 ] && touch lens/runs/REPLAY-BUFFER2-DONE
exit "$rc"
