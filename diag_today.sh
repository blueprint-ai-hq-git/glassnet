#!/bin/bash
cd "/run/media/yahya/HARD DISK 4/GlassNet"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
P=/home/yahya/hermes-env/bin/python
echo "=== 3WAY $(date '+%F %T') ==="
env -u PYTHONPATH -u PYTHONHOME OMP_NUM_THREADS=2 nice -n 19 $P -u compare3way.py 2>&1 | grep -vE 'Welcome|tcsetattr|env:'
echo "=== SUITE2345 $(date '+%F %T') ==="
env -u PYTHONPATH -u PYTHONHOME OMP_NUM_THREADS=2 nice -n 19 $P -u run_suite.py --sizes 10M,50M --stages pre,post --tests 2,3,4,5 2>&1 | grep -vE 'Welcome|tcsetattr|env:'
echo "=== DIAG DONE $(date '+%F %T') ==="
