#!/usr/bin/env bash
# THE DETACHED LAUNCHER - start a project arm so it survives the agent turn that started it.
#
# WHY (measured twice): a training arm started from an agent tool cell with plain backgrounding dies
# with that cell. run_wide_matched.sh lost its density arm at ep 6 of 30 with exit 143 (SIGTERM), and
# run_wide_matched_clean.sh lost its arm at ep 8 of 30 with no exit line at all - the wrapper bash pid
# (2831) simply vanished. Both arms were healthy when killed (GPU 48 C, 1.1 GB VRAM, epochs of 240 s).
# So the launch is the bug, not the recipe.
#
# Usage:  bash lens/scripts/launch_detached.sh lens/scripts/run_some_arm.sh [tag]
# Puts the arm in its own session (setsid), no controlling terminal, stdin from /dev/null, nice 19 and
# idle IO class, so it keeps running after this turn ends and never competes with his desktop.
set -u
ROOT="/run/media/yahya/HARD DISK 4/GlassNet"
cd "$ROOT" || exit 2
SCRIPT="${1:?usage: launch_detached.sh <script> [tag]}"
TAG="${2:-$(basename "$SCRIPT" .sh)}"
[ -f "$SCRIPT" ] || { echo "REFUSING: no such script $SCRIPT" >&2; exit 4; }
mkdir -p "$ROOT/lens/runs/_tmp"
OUT="$ROOT/lens/runs/_tmp/${TAG}.out"
PIDFILE="$ROOT/lens/runs/_tmp/${TAG}.pid"
setsid nice -n 19 ionice -c 3 bash "$SCRIPT" > "$OUT" 2>&1 < /dev/null &
PID=$!
echo "$PID" > "$PIDFILE"
sleep 1
if kill -0 "$PID" 2>/dev/null; then
  echo "LAUNCHED $TAG pid=$PID session=$(ps -o sess= -p "$PID" 2>/dev/null | tr -d ' ') out=$OUT"
else
  echo "REFUSING: $TAG exited immediately - see $OUT" >&2
  exit 5
fi
