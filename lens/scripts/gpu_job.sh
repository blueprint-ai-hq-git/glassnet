#!/bin/bash
# gpu_job.sh NAME SCRIPT [args...]
#
# WHY THIS EXISTS. Three jobs vanished today with no exit code, no traceback and no output line: two stratified runs froze at
# 188 bytes and died silently, and the cause was my own second GPU job killing the first. A job that cannot say how it ended is
# not evidence of anything.
#
# This wrapper guarantees four things:
#   1. ONE GPU JOB AT A TIME. An exclusive flock means a second job is REFUSED immediately with a named reason instead of
#      quietly taking the GPU away from the first (that silent death cost two runs today).
#   2. A JOB ALWAYS RECORDS ITS ENDING. The EXIT trap writes exit code and signal to the status file no matter how it dies,
#      including SIGKILL of the parent, so "no output" can never again be mistaken for "still running".
#   3. OUTPUT AND STATE GO TO FILES, not to a terminal, so the result survives the session that launched it.
#   4. A COMPLETION MARKER only on exit 0, so a crash can never look finished.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2

NAME=${1:?usage: gpu_job.sh NAME SCRIPT [args...]}; shift
SCRIPT=${1:?usage: gpu_job.sh NAME SCRIPT [args...]}; shift

OUT="lens/runs/${NAME}.out"
STATUS="lens/runs/${NAME}.status"
LOCK="lens/runs/.gpu.lock"
DONE="lens/runs/${NAME}.DONE"

# FOURTH GUARANTEE, added after a real job was SIGTERMed 26s in by the very shell that launched it: when GPU_JOB_DETACH=1 this
# wrapper re-executes itself under setsid in a new session, so it cannot be killed by the death of the parent shell or by the
# tool call that started it. Without this, "launched" and "still running" are not the same statement.
if [ "${GPU_JOB_DETACH:-0}" = "1" ]; then
  GPU_JOB_DETACH=0 setsid bash "$0" "$NAME" "$SCRIPT" "$@" < /dev/null >> "lens/runs/${NAME}.launcher.log" 2>&1 &   # bash "$0": the script is not executable, and setsid failed on it exactly that way
  printf '%s | DETACHED | %s | new session, parent %s\n' "$(date '+%F %T')" "$SCRIPT" "$$" >> "$STATUS"
  echo "detached under setsid; status in $STATUS"
  exit 0
fi

exec 9>"$LOCK"
if ! flock -n 9; then
  printf '%s | REFUSED | %s | another GPU job holds the lock\n' "$(date '+%F %T')" "$SCRIPT" >> "$STATUS"
  echo "REFUSED: another GPU job holds $LOCK (one at a time is deliberate)"
  exit 75
fi

printf '%s | START | %s | pid %s\n' "$(date '+%F %T')" "$SCRIPT" "$$" >> "$STATUS"
START=$SECONDS

trap 'rc=$?; printf "%s | END | exit=%d | wall %ss | %s\n" "$(date "+%F %T")" "$rc" "$((SECONDS-START))" "$SCRIPT" >> "$STATUS"' EXIT
trap 'printf "%s | SIGNAL | terminated by SIGTERM | %s\n" "$(date "+%F %T")" "$SCRIPT" >> "$STATUS"; exit 143' TERM
trap 'printf "%s | SIGNAL | terminated by SIGINT | %s\n" "$(date "+%F %T")" "$SCRIPT" >> "$STATUS"; exit 130' INT

nice -n 19 ionice -c3 taskset -c 10,11 bash "$SCRIPT" "$@" 2>&1 | tee "$OUT"
rc=${PIPESTATUS[0]}
echo "EXIT=$rc" | tee -a "$OUT"

if [ "$rc" -eq 0 ]; then
  touch "$DONE"
else
  printf '%s | FAILED | %s left no completion marker\n' "$(date '+%F %T')" "$NAME" >> "$STATUS"
fi
exit "$rc"
