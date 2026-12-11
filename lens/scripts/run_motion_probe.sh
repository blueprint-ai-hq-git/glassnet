#!/usr/bin/env bash
# Delta's arm: does has_motion need a SECOND PATCH PROJECTION, or TEMPORAL DIFFERENCING?
# Launched through systemd so it survives the end of the agent turn.
#
# The run writes:
#   lens/runs/video/MOTION-PROBE-LOG.txt   (everything printed)
#   lens/runs/video/MOTION-PROBE-<stamp>.json (the numbers)
#   lens/runs/video/_motion_probe_decode_cache.npz (the decoded clips, reused by later runs)
#
# Nothing is deleted; the output file is stamped, so an older run is never overwritten.
set -uo pipefail

ROOT="/run/media/yahya/HARD DISK 4/GlassNet"
LOG="$ROOT/lens/runs/video/MOTION-PROBE-LOG.txt"
STATUS="$ROOT/lens/runs/video/MOTION-PROBE-STATUS.txt"

unset PYTHONPATH PYTHONHOME
export PYTHONPATH="$ROOT:$ROOT/lens:$ROOT/lens/scripts"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
export PYTHONUNBUFFERED=1
export GLASSNET_PROJ="$ROOT"

cd "$ROOT" || exit 9

trap 'rc=$?; echo "exit=$rc signal=TERM at $(date "+%F %T")" >> "$STATUS"' TERM

{
  echo "=== START $(date '+%F %T') ==="
  echo "who: delta | arm: has_motion - second projection vs temporal differencing"
} >> "$STATUS"

taskset -c 8,9 nice -n 19 ionice -c3 \
  "$ROOT/.venv-gpu/bin/python" -u "$ROOT/lens/scripts/bench_real_video_motion_probe.py" \
  >> "$LOG" 2>&1
rc=$?

echo "exit=$rc at $(date '+%F %T')" >> "$STATUS"
if [ "$rc" -eq 0 ]; then
  echo "DONE $(date '+%F %T')" >> "$STATUS"
else
  echo "INCOMPLETE rc=$rc (a killed run is not a result)" >> "$STATUS"
fi
exit "$rc"
