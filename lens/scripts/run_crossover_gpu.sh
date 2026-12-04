#!/bin/bash
# CIPHER FOR THE MACHINE QUEUE: the GPU crossover sweep, owed since the launcher bug.
set -uo pipefail
TREE="/home/yahya/glassnet-public-prep"
[ -x "$TREE/tools/run_crossover_arm.sh" ] || { echo "MISSING launcher" >&2; exit 3; }
exec /bin/bash "$TREE/tools/run_crossover_arm.sh"
