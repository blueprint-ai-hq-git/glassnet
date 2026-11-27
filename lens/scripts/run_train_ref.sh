#!/bin/bash
# THE GROUNDING ARM. Same 512-wide readable model, same recipe, same seed, same epochs; ONE variable: the targets reference the
# question's numbers (<qN>) and earlier results (<rN>) instead of typing digits. The model therefore CANNOT invent an operand.
# PREDICTION: refs resolve on >= 90 pc of emitted steps (was 10.20 pc for two real operands), and chains fully verified by the
# calculator rise from 0.00 pc to >= 25.00 pc.
# FALSIFIER: under 8.00 pc fully-verified means the index format did not transfer, and the bottleneck is not operand grounding.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)" || exit 1
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
export PYTHONPATH="$ROOT:$ROOT/lens/scripts:$ROOT/lens/runs/_tmp"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export CHAT_DATA_DIR="$ROOT/data/math/prepared_ref"
export TC_CONCEPTS="chat_concepts_maths"
export CHAIN_METRIC_SRC="$ROOT/data/math/chains/chain_corpus_ref.json"
export CHAIN_FORMAT="ref"
echo "=== GROUNDING ARM: reference targets ==="; date '+%H:%M:%S'
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/runs/_tmp/train_chat_prefix3.py \
  --d 512 --window 32 --epochs 10 --lr-decay 0.7 --batch 128 --device gpu \
  --assistant-only --seed 0 --out math_ref --max-windows 900000 --report-gen 200
echo "TRAIN EXIT=$?"; date '+%H:%M:%S'; touch lens/runs/TRAIN-REF-DONE
