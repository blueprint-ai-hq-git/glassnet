#!/bin/bash
# Overnight supervisor: auto-resumes training from the newest rolling checkpoint after ANY crash (incl. NaN assert).
cd "/run/media/yahya/HARD DISK 4/GlassNet"
for i in $(seq 1 40); do
  echo "=== attempt $i at $(date '+%F %T') ===" >> /tmp/overnight.txt
  env -u PYTHONPATH -u PYTHONHOME OMP_NUM_THREADS=2 nice -n 19 /home/yahya/hermes-env/bin/python train_ctx.py --mode train --sizes 50M,100M --steps 2000,2000,2000,3000 >> /tmp/overnight.txt 2>&1
  rc=$?
  if [ $rc -eq 0 ]; then echo "TRAINING COMPLETE at $(date '+%F %T')" >> /tmp/overnight.txt; break; fi
  echo "crash rc=$rc - resuming from rolling checkpoints" >> /tmp/overnight.txt
  sleep 15
done
echo exit=$?
