#!/bin/bash
# ORPO redo + suite chain: waits for the bench to finish, purges the tainted ORPO artifacts
# (1-step-repeated resumes from the pre-Stage-A roll), reruns clean ORPO on the verified
# Stage-A checkpoints, gates, then the 100K suite.
cd "/run/media/yahya/HARD DISK 4/GlassNet"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
P=/home/yahya/hermes-env/bin/python
while pgrep -f "[b]ench_capacity.py|[r]un_suite.py" > /dev/null; do sleep 30; done
echo "=== ORPO-REDO starting (GPU free) $(date '+%F %T') ===" >> /tmp/pipeline.txt
rm -rf lens/runs/roll-ORPO-10M lens/runs/roll-ORPO-50M
rm -f lens/runs/GLASSNET-CTX-10M-ORPO.pt lens/runs/GLASSNET-CTX-50M-ORPO.pt
run_stage () {
  local name="$1"; shift
  for i in $(seq 1 30); do
    echo "=== $name attempt $i $(date '+%F %T') ===" >> /tmp/pipeline.txt
    env -u PYTHONPATH -u PYTHONHOME OMP_NUM_THREADS=2 nice -n 19 $P "$@" >> /tmp/pipeline.txt 2>&1
    rc=$?
    if [ $rc -eq 0 ]; then echo "=== $name COMPLETE $(date '+%F %T') ===" >> /tmp/pipeline.txt; return 0; fi
    echo "=== $name crashed rc=$rc, retrying ===" >> /tmp/pipeline.txt
    sleep 15
  done
  echo "=== $name EXHAUSTED ===" >> /tmp/pipeline.txt
  return 1
}
gate_ok=1
if run_stage "ORPO2" orpo_ctx.py --sizes 10M,50M --steps 1500,1500; then
  for s in 10M 50M; do
    if ! $P verify_stage.py ORPO $s 1500 >> /tmp/pipeline.txt 2>&1; then
      gate_ok=0
      echo "=== ORPO2 GATE FAILED for $s ===" >> /tmp/pipeline.txt
    fi
  done
else
  gate_ok=0
  echo "=== ORPO2 stage failed ===" >> /tmp/pipeline.txt
fi
if [ "$gate_ok" = "1" ]; then
  run_stage "SUITE2" run_suite.py --sizes 10M,50M --stages pre,post --tests 1,2,3,4,5
fi
echo "REDO CHAIN DONE $(date '+%F %T')"
