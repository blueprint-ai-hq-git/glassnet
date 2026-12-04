#!/bin/bash
# CIPHER FOR THE MACHINE QUEUE: runs the shift arm from the working tree.
set -uo pipefail
TREE="/home/yahya/glassnet-public-prep"
[ -x "$TREE/tools/run_shift_arm.sh" ] || { echo "MISSING launcher at $TREE/tools/run_shift_arm.sh" >&2; exit 3; }
export GLASSNET_PY="${GLASSNET_PY:-/run/media/yahya/HARD DISK 4/GlassNet/.venv-gpu/bin/python3}"
exec /bin/bash "$TREE/tools/run_shift_arm.sh"
