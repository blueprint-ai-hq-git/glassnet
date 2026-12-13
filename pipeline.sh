#!/bin/bash
# Full pipeline v2: Stage A -> gate -> Stage B ORPO -> gate -> Suite. Hard stage gates between
# stages (abort loudly, never cascade). Retries each stage from rolling checkpoints.
cd "/run/media/yahya/HARD DISK 4/GlassNet"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
P=/home/yahya/hermes-env/bin/python
T=4000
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
# ---- Stage A (balanced whole-example SFT), gated ----
gate_ok=1
if run_stage "SFT" train_balanced.py --sizes 10M,50M --steps $T,$T; then
  for s in 10M 50M; do
    if ! $P verify_stage.py SFT $s $T >> /tmp/pipeline.txt 2>&1; then
      gate_ok=0
      echo "=== SFT GATE FAILED for $s - ABORTING, no ORPO ===" >> /tmp/pipeline.txt
    fi
  done
else
  gate_ok=0
  echo "=== SFT stage failed - ABORTING, no ORPO ===" >> /tmp/pipeline.txt
fi
# ---- Stage B (ORPO), gated ----
gate_ok2=0
if [ "$gate_ok" = "1" ]; then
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
else
  echo "=== ORPO NOT LAUNCHED (Stage-A gate failed) ===" >> /tmp/pipeline.txt
fi
# ---- Suite, gated ----
if [ "$gate_ok2" = "1" ]; then
  run_stage "SUITE" run_suite.py --sizes 10M,50M --stages pre,post --tests 1,2,3,4,5
else
  echo "=== SUITE NOT LAUNCHED (upstream gate failed) ===" >> /tmp/pipeline.txt
fi
echo "PIPELINE DONE $(date '+%F %T')"
