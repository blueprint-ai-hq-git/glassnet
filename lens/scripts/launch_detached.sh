#!/bin/bash
# DETACHED LAUNCHER - use this instead of "nohup ... &" for anything that must outlive the turn.
#
# WHY: on 2026-11-13 the group-32 RL arm (logs/rl_group/g32_s0.log) printed its warm start and then stopped dead - no traceback,
# 14 GB RAM with 9 GB free so not OOM, and the chain process was gone. The cause was the launch method: a chain started with
# "nohup ... &" from a tool cell dies with that cell's process group. systemd-run --user makes the run a unit of its own, which is
# what every earlier surviving arm used.
#
# Usage: launch_detached.sh <unit-name> <script-path> [label]
set -u
UNIT="$1"; SCRIPT="$2"; LABEL="${3:-$(basename "$SCRIPT" .sh)}"
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
if systemctl --user is-active --quiet "glassnet-$UNIT"; then
    echo "REFUSED: unit glassnet-$UNIT is already active"; exit 2
fi
systemd-run --user --unit="glassnet-$UNIT" --collect \
    --working-directory="/run/media/yahya/HARD DISK 4/GlassNet" \
    bash -c "bash '/home/yahya/.local/bin/glassnet_chain.sh' '$SCRIPT' '$LABEL'" \
    && echo "launched as glassnet-$UNIT (survives the turn)"
