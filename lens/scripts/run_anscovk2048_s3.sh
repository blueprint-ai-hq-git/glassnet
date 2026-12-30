#!/bin/bash
# run_anscovk2048_s3.sh - 2026-12-29: SEED-3 replication of the k=2048 + ANSWER-COVERAGE arm.
# Byte-identical recipe to run_anscovk2048.sh / run_anscovk2048_s2.sh except POOL_SEED=3 and new output paths.
# Pre-registered gate in lens/runs/ANSCOVK2048-S3-PREDICTIONS.txt.
# New run dir roll-ANSCOVK2048-S3-100M (nothing overwritten or deleted).
#
# 2026-12-30 10:03: POOL_PATH switched to the FROZEN snapshot data/poolBIG/poolv1.jsonl.
# Reason: this arm started 08:59 from data/poolBIG/pool.jsonl (295,391 rows, 4,430 short-direct,
# log line 1-2). At 09:07 build_answer_cov2.py APPENDED the 1,846 arith-add2/arith-mul2 rows to
# pool.jsonl in place for the next arm (ANSCOV2). A crash-restart of this arm would then have
# silently resumed on a different pool and broken its "identical recipe" pre-registration.
# poolv1.jsonl = pool.jsonl minus kind in {arith-add2, arith-mul2}; verified 295,391 rows,
# short-direct 4,430, tracks {chat:133498, math:105751, code:43944, book:12198} = exactly what
# this run loaded. Nothing deleted; pool.jsonl (297,237 rows) is left untouched for ANSCOV2.
set -uo pipefail
export PATH="/usr/local/bin:/usr/bin:/bin:$HOME/.local/bin"
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
PY=/home/yahya/hermes-env/bin/python
export OMP_NUM_THREADS=6 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export GLASSNET_TOPK=2048
export POOL_PATH=data/poolBIG/poolv1.jsonl
export POOL_VAL_FROM=data/valBIG/val.jsonl
export POOL_EOS_W=1.0
export POOL_CHUNKS=4
export POOL_TRACK_W="chat:0.45,math:0.15,code:0.20,book:0.20"
export POOL_SHORT_P=0.8

echo "=== SEED-3 replication of k=2048 + ANSWER-COVERAGE arm: from roll-BIG2-100M/best.pt, 18000 steps, lr 1e-5, POOL_SHORT_P 0.8, GLASSNET_TOPK 2048, POOL_SEED 3 ==="
POOL_SEED=3 POOL_SIZE=100M POOL_STEPS=18000 POOL_LR=1e-5 \
POOL_SRC=lens/runs/roll-BIG2-100M/best.pt \
POOL_OUT=lens/runs/roll-ANSCOVK2048-S3-100M \
  nice -n 19 ionice -c 3 $PY -u train_pool.py > lens/runs/anscovk2048_s3_sft.log 2>&1
echo "anscovk2048 s3 sft rc=$?"

nice -n 19 ionice -c 3 $PY -u eval_speech.py lens/runs/roll-ANSCOVK2048-S3-100M/best.pt > lens/runs/anscovk2048_s3_gate.txt 2>&1
echo "anscovk2048 s3 eval_speech rc=$?"
nice -n 19 ionice -c 3 $PY -u probe_chat.py lens/runs/roll-ANSCOVK2048-S3-100M/best.pt 100M 48 > lens/runs/anscovk2048_s3_probe.txt 2>&1
echo "anscovk2048 s3 probe rc=$?"
PROBE_ARITH_OUT=lens/runs/ANSCOVK2048-S3-ARITH.json \
  nice -n 19 ionice -c 3 $PY -u probe_arith.py lens/runs/roll-ANSCOVK2048-S3-100M/best.pt 100M 16 > lens/runs/anscovk2048_s3_arith.txt 2>&1
echo "anscovk2048 s3 arith rc=$?"
$PY -u lens/scripts/anscovk2048_s3_gate.py > lens/runs/ANSCOVK2048-S3-VERDICT.txt 2>&1
echo "anscovk2048 s3 verdict rc=$?"
tail -3 lens/runs/ANSCOVK2048-S3-VERDICT.txt
echo "OUTCOME: ANSCOVK2048S3_DONE"
