#!/bin/bash
# Suite-only chain: ORPO gates -> 100K 5-part suite. Run after bench_capacity completes.
cd "/run/media/yahya/HARD DISK 4/GlassNet"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
P=/home/yahya/hermes-env/bin/python
gate_ok2=1
for s in 10M 50M; do
  if ! $P verify_stage.py ORPO $s 1500 >> /tmp/pipeline.txt 2>&1; then
    gate_ok2=0
    echo "=== ORPO GATE FAILED for $s - SUITE ABORTED ===" >> /tmp/pipeline.txt
  fi
done
if [ "$gate_ok2" = "1" ]; then
  for i in $(seq 1 30); do
    echo "=== SUITE attempt $i $(date '+%F %T') ===" >> /tmp/pipeline.txt
    env -u PYTHONPATH -u PYTHONHOME OMP_NUM_THREADS=2 nice -n 19 $P run_suite.py --sizes 10M,50M --stages pre,post --tests 1,2,3,4,5 >> /tmp/pipeline.txt 2>&1
    rc=$?
    if [ $rc -eq 0 ]; then echo "=== SUITE COMPLETE $(date '+%F %T') ===" >> /tmp/pipeline.txt; break; fi
    echo "=== SUITE crashed rc=$rc, retrying ===" >> /tmp/pipeline.txt
    sleep 15
  done
fi
echo "SUITE CHAIN DONE $(date '+%F %T')"
