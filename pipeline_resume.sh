#!/bin/bash
# Resume pipeline: Stage A already verified (gates PASS step 4000). ORPO -> gate -> 100K Suite -> 3M bench.
cd "/run/media/yahya/HARD DISK 4/GlassNet"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
P=/home/yahya/hermes-env/bin/python
O=1500
run_stage () {
  local name="$1"; shift
  for i in $(seq 1 30); do
    echo "=== $name attempt $i $(date '+%F %T') ===" >> /tmp/pipeline.txt
    env -u PYTHONPATH -u PYTHONHOME OMP_NUM_THREADS=2 nice -n 19 $P "$@" >> /tmp/pipeline.txt 2>&1
    rc=$?
    if [ $rc -eq 0 ]; then echo "=== $name COMPLETE $(date '+%F %T') ===" >> /tmp/pipeline.txt; return 0; fi
    echo "=== $name crashed rc=$rc, retrying from checkpoints ===" >> /tmp/pipeline.txt
    sleep 15
  done
  echo "=== $name EXHAUSTED ===" >> /tmp/pipeline.txt
  return 1
}
# ---- Stage B (ORPO on the verified converged Stage-A checkpoints), gated ----
gate_ok2=0
if run_stage "ORPO" orpo_ctx.py --sizes 10M,50M --steps $O,$O; then
  gate_ok2=1
  for s in 10M 50M; do
    if ! $P verify_stage.py ORPO $s $O >> /tmp/pipeline.txt 2>&1; then
      gate_ok2=0
      echo "=== ORPO GATE FAILED for $s - ABORTING, no SUITE ===" >> /tmp/pipeline.txt
    fi
  done
else
  echo "=== ORPO stage failed - ABORTING, no SUITE ===" >> /tmp/pipeline.txt
fi
# ---- 100K Suite, gated ----
if [ "$gate_ok2" = "1" ]; then
  run_stage "SUITE" run_suite.py --sizes 10M,50M --stages pre,post --tests 1,2,3,4,5
else
  echo "=== SUITE NOT LAUNCHED (ORPO gate failed) ===" >> /tmp/pipeline.txt
fi
# ---- 3M capacity + single-query latency proof (independent of gates, needs idle GPU) ----
if ! pgrep -f "[r]un_suite.py" > /dev/null; then
  run_stage "BENCH" bench_capacity.py
fi
echo "RESUME PIPELINE DONE $(date '+%F %T')"
