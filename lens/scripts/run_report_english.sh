#!/bin/bash
# read what the English model actually writes. resumed at the final epoch with the same epoch count, so the epoch loop is empty
# and nothing is retrained - only the held-out greedy decode runs.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)" || exit 1
cd "$ROOT" || exit 1
export PYTHONPATH="$ROOT:$ROOT/lens/scripts:$ROOT/lens/runs/_tmp"
export CD_KEEP_SPACE=1
export CHAT_DATA_DIR="$ROOT/data/chat/prepared_sp"
export TC_CONCEPTS="chat_concepts"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/runs/_tmp/train_chat_prefix3.py \
  --d 512 --window 64 --epochs 6 --batch 64 --device gpu --assistant-only --seed 0 \
  --out english_sp --max-windows 400000 --report-sample 3 \
  --resume "$ROOT/lens/runs/chat/english_sp_ep6.npz" --resume-ep 6
echo "REPORT EXIT=$?"
