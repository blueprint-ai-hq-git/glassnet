#!/bin/bash
cd "/run/media/yahya/HARD DISK 4/GlassNet"
if pgrep -f "[r]un_suite.py" > /dev/null; then echo "ALREADY RUNNING"; exit 0; fi
setsid nohup env -u PYTHONPATH -u PYTHONHOME OMP_NUM_THREADS=2 /home/yahya/hermes-env/bin/python -u run_suite.py --sizes 10M,50M --stages pre,post --tests 2,3,4 > /tmp/suite234.txt 2>&1 < /dev/null &
echo "LAUNCHED pid=$(pgrep -f 'run_suite.py --sizes' | head -1) at $(date '+%F %T')"
