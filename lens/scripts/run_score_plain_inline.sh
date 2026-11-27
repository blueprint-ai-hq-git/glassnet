#!/bin/bash
# SAME metric, SAME code path, on the POINTERLESS checkpoint - so the pointer comparison is apples to apples.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)" || exit 1
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
export PYTHONPATH="$ROOT:$ROOT/lens/scripts:$ROOT/lens/runs/_tmp"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export CHAT_DATA_DIR="$ROOT/data/math/prepared_chains"
export TC_CONCEPTS="chat_concepts_maths"
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/runs/_tmp/train_chat_prefix3.py \
  --d 512 --window 32 --epochs 10 --batch 128 --device gpu \
  --assistant-only --seed 0 --out math_chains --max-windows 900000 \
  --resume "$ROOT/lens/runs/chat/math_chains_ep10.npz" --resume-ep 10 --report-gen 40
echo "PLAIN-METRIC EXIT=$?"
