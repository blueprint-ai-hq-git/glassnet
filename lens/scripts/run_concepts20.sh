#!/bin/bash
# CIPHER: twenty concepts, the learned head with sleeve/collar/hem/texture supervised in.
set -uo pipefail
TREE="/home/yahya/glassnet-public-prep"
[ -x "$TREE/tools/run_concepts20_arm.sh" ] || { echo "MISSING launcher" >&2; exit 3; }
export GLASSNET_PY="${GLASSNET_PY:-/run/media/yahya/HARD DISK 4/GlassNet/.venv-gpu/bin/python3}"
exec /bin/bash "$TREE/tools/run_concepts20_arm.sh"
