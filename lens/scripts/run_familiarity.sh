#!/bin/bash
# CIPHER: familiarity (label-smoothing) arm.
set -uo pipefail
TREE="/home/yahya/glassnet-public-prep"
[ -x "$TREE/tools/run_familiarity_arm.sh" ] || { echo "MISSING launcher" >&2; exit 3; }
export GLASSNET_PY="${GLASSNET_PY:-/run/media/yahya/HARD DISK 4/GlassNet/.venv-gpu/bin/python3}"
exec /bin/bash "$TREE/tools/run_familiarity_arm.sh"
