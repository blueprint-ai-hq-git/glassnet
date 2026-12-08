#!/usr/bin/env bash
set -euo pipefail
# script lives in lens/scripts/, so the project root is two levels up (an earlier version used one level and looked for
# the interpreter inside lens/, which failed with exit 127 - recorded rather than quietly patched)
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
unset PYTHONPATH PYTHONHOME || true
export GLASSNET_PRIVATE_ROOT="$PWD"
test -x "$PWD/.venv-gpu/bin/python3" || { echo "REFUSING: no interpreter at $PWD/.venv-gpu/bin/python3"; exit 3; }
nice -n 19 ionice -c3 "$PWD/.venv-gpu/bin/python3" "$PWD/tools/upload_readable_hf.py"
