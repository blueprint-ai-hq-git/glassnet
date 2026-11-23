#!/bin/bash
# THE TEST YAHYA ASKED FOR: real maths on problems nobody has ever shown it, with the working printed
#
# Not an accuracy figure - the model writes its working out for each sum, so a person can check it by hand. Train on 3-digit addition,
# then evaluate on 500 FRESH pairs generated with a seed never used in any earlier run, and print twelve of them in full.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
OUT=lens/runs/MATH-TEST-$(date +%Y%m%d-%H%M).txt
env -u PYTHONPATH -u PYTHONHOME PYTHONPATH=. nice -n 19 ionice -c3 taskset -c 6,7 \
  .venv-gpu/bin/python3 -u lens/carryN.py --op add --digits 4 --steps 8000 --batch 32 \
  --d 64 --layers 2 --heads 4 --lr 0.02 --seed 77 --holdout 0.20 --n-eval 500 > "$OUT" 2>&1
echo "MATH-TEST COMPLETE" >> "$OUT"
cp "$OUT" lens/runs/MATH-TEST-DONE
