#!/bin/bash
# score an ATTENTION checkpoint through the model's own forward, because the official scorer has no attention path at all.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)" || exit 1
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
export PYTHONPATH="$ROOT:$ROOT/lens/scripts:$ROOT/lens/runs/_tmp"
export OMP_NUM_THREADS=2
export CHAT_DATA_DIR="$ROOT/data/math/prepared_chains"
export TC_CONCEPTS="chat_concepts_maths"
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/score_attn_model.py
echo "SCORE-ATTN EXIT=$?"
