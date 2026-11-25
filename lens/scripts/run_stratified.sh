#!/bin/bash
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
nice -n 19 ionice -c3 taskset -c 10,11 \
  .venv-gpu/bin/python3 -u exp_stratified_vs_random.py 2>&1 | tee lens/runs/STRATIFIED-VS-RANDOM.out
rc=${PIPESTATUS[0]}
echo "STRATIFIED EXIT=$rc" | tee -a lens/runs/STRATIFIED-VS-RANDOM.out
[ "$rc" -eq 0 ] && touch lens/runs/STRATIFIED-VS-RANDOM-DONE
exit "$rc"
