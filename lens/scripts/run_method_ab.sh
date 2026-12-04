#!/bin/bash
# CIPHER: the matched A/B (our training method vs the standard loop) on the project disk.
set -uo pipefail
export GLASSNET_ROOT="/run/media/yahya/HARD DISK 4/GlassNet"
export GLASSNET_TRAINER="/run/media/yahya/HARD DISK 4/GlassNet/lens/runs/_tmp/train_chat_prefix3.py"
[ -f "$GLASSNET_TRAINER" ] || { echo "REFUSING: trainer missing" >&2; exit 2; }
[ -d "$GLASSNET_ROOT/data/chat/prepared_bpe" ] || { echo "REFUSING: corpus missing" >&2; exit 2; }
exec /bin/bash /home/yahya/glassnet-public-prep/tools/run_method_ab.sh
