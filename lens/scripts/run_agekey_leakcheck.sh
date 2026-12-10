#!/usr/bin/env bash
# Launcher for tools/delayed_recall_leakcheck.py - decides the open SUSPECT flag left by lens/runs/AGEKEY-PROBE.txt.
# Frozen-copy self-protection: bash reads scripts by byte offset, so a rewrite during a live run would be read mid-file.
set -u
if [ "${1:-}" != "--frozen-copy" ]; then
  mkdir -p "/run/media/yahya/HARD DISK 4/GlassNet/lens/runs/_tmp"
  FROZEN="/run/media/yahya/HARD DISK 4/GlassNet/lens/runs/_tmp/$(basename "$0" .sh).live-$$.sh"
  cp "$0" "$FROZEN" || { echo "REFUSING: cannot freeze a copy of $0" >&2; exit 2; }
  exec bash "$FROZEN" --frozen-copy "$@"
fi
ROOT="/run/media/yahya/HARD DISK 4/GlassNet"
cd "$ROOT" || exit 2
unset PYTHONPATH PYTHONHOME
export PYTHONPATH="$ROOT:$ROOT/lens"
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3
PY="$ROOT/.venv-gpu/bin/python3"; [ -x "$PY" ] || PY=python3
"$PY" -c "import numpy" 2>/dev/null || { echo "REFUSING: $PY cannot import numpy" >&2; exit 2; }
LOG="$ROOT/lens/runs/AGEKEY-LEAKCHECK-$(date +%Y%m%d-%H%M).log"
echo "start $(date -Is) py=$PY steps=${STEPS:-3000} delays=${DELAYS:-1,2}" > "$LOG"
nice -n 19 ionice -c 3 "$PY" "$ROOT/tools/delayed_recall_leakcheck.py" >> "$LOG" 2>&1
echo "exit $? at $(date -Is)" >> "$LOG"
echo "$LOG"
