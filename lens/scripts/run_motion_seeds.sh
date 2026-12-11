#!/usr/bin/env bash
# Delta's second arm: is the temporal-differencing win on has_motion REAL, or an artefact of a lucky
# seed and of the extra channel width?
#
# Three arms x three seeds, paired:
#   A baseline 3 channels, C temporal |f2-f0|, E CONTROL 4th channel = copy of f1 (redundant, no new info)
# E holds width and parameter count fixed against C, so C - E isolates the CONTENT of the 4th plane.
#
# Writes: lens/runs/video/MOTION-SEEDS-LOG.txt, MOTION-SEEDS-<stamp>.json, MOTION-SEEDS-STATUS.txt
set -uo pipefail

ROOT="/run/media/yahya/HARD DISK 4/GlassNet"
LOG="$ROOT/lens/runs/video/MOTION-SEEDS-LOG.txt"
STATUS="$ROOT/lens/runs/video/MOTION-SEEDS-STATUS.txt"

unset PYTHONPATH PYTHONHOME
export PYTHONPATH="$ROOT:$ROOT/lens:$ROOT/lens/scripts"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
export PYTHONUNBUFFERED=1
export GLASSNET_PROJ="$ROOT"

cd "$ROOT" || exit 9
trap 'rc=$?; echo "exit=$rc signal=TERM at $(date "+%F %T")" >> "$STATUS"' TERM

{ echo "=== START $(date '+%F %T') ==="; echo "who: delta | arm: motion seeds + redundant-channel control"; } >> "$STATUS"

taskset -c 8,9 nice -n 19 ionice -c3 \
  "$ROOT/.venv-gpu/bin/python" -u "$ROOT/lens/scripts/bench_real_video_motion_seeds.py" \
  >> "$LOG" 2>&1
rc=$?

echo "exit=$rc at $(date '+%F %T')" >> "$STATUS"
if [ "$rc" -eq 0 ]; then echo "DONE $(date '+%F %T')" >> "$STATUS"; else echo "INCOMPLETE rc=$rc" >> "$STATUS"; fi
exit "$rc"
