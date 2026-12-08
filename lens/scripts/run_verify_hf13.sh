#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
unset PYTHONPATH PYTHONHOME || true
export CHAT_DATA_DIR="$PWD/data/chat/prepared_bpe" TC_CONCEPTS=chat_concepts_wide_all
nice -n 19 ionice -c3 "$PWD/.venv-gpu/bin/python3" "$PWD/tools/verify_hf_13wire.py"
