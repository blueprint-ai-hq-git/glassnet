#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
unset PYTHONPATH PYTHONHOME || true
export PROJ="$PWD"
nice -n 19 ionice -c3 "$PWD/.venv-gpu/bin/python3" "$PWD/tools/upload_13wire_hf.py"
