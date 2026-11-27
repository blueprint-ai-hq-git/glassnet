#!/bin/bash
# before training a router: can the calculator produce the reference answer for in-domain held-out questions at all?
# prediction single-step reachability >= 40.00%; falsifier < 15.00%.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)" || exit 1
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
export OMP_NUM_THREADS=2
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/tool_ceiling.py
echo "CEILING EXIT=$?"
