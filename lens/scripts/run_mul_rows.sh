#!/bin/bash
# MULTIPLICATION WITH WRITTEN PARTIAL-PRODUCT ROWS - the fix arXiv:2407.15360 says works.
# 2 digits then 3 digits, 500 held-out each. Numbers are reported, never assumed.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
echo "=== 2-digit x 2-digit, written rows ==="
env -u PYTHONPATH -u PYTHONHOME PYTHONPATH=. nice -n 19 ionice -c3 taskset -c 6,7 \
  .venv-gpu/bin/python3 -u lens/mul_partial.py --digits 2 --steps 8000 --n-eval 500 --seed 0
echo "=== 3-digit x 3-digit, written rows ==="
env -u PYTHONPATH -u PYTHONHOME PYTHONPATH=. nice -n 19 ionice -c3 taskset -c 6,7 \
  .venv-gpu/bin/python3 -u lens/mul_partial.py --digits 3 --steps 12000 --n-eval 500 --seed 0
echo "MUL-ROWS COMPLETE"
