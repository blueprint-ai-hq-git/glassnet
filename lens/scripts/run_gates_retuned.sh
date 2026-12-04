#!/bin/bash
set -uo pipefail
export GLASSNET_ROOT="/run/media/yahya/HARD DISK 4/GlassNet"
export GLASSNET_TRAINER="$GLASSNET_ROOT/lens/runs/_tmp/train_chat_prefix3.py"
exec /bin/bash /home/yahya/glassnet-public-prep/tools/run_gates_retuned.sh
