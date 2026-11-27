#!/bin/bash
# BPE ARM: byte-level tokeniser, ZERO unknown tokens. One variable against glassnet-w128, which reached ASST acc 24.21 pc but spent
# 33.3 pc of its generated tokens on <unk>. Same d512, same window 128, same 6 epochs, same seed, same concept layer.
# PREDICTION: <unk> in generated text is exactly 0.0 pc (by construction) and ASST per-token accuracy >= 24.21 pc.
# FALSIFIER: accuracy under 20.00 pc means removing <unk> cost more than it bought, i.e. the 3.1 pc token-efficiency penalty
# documented in the earlier BPE test dominates on this corpus.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)" || exit 1
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
export PYTHONPATH="$ROOT:$ROOT/lens/scripts:$ROOT/lens/runs/_tmp"
export CHAT_DATA_DIR="$ROOT/data/chat/prepared_bpe"
export TC_CONCEPTS="chat_concepts_wide"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
echo "=== BPE ARM: 6,256 symbols, 0 unknown ==="; date '+%H:%M:%S'
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/runs/_tmp/train_chat_prefix3.py \
  --d 512 --window 128 --epochs 6 --lr-decay 0.8 --batch 32 --device gpu \
  --assistant-only --seed 0 --out english_bpe --max-windows 400000 --report-sample 3
echo "TRAIN EXIT=$?"; date '+%H:%M:%S'; touch lens/runs/TRAIN-BPE-DONE
