#!/usr/bin/env bash
# Waits for the density-matched trainer to exit, then runs the epoch-30 verdict.
# WHY: the trainer (epoch 28/30 at 13:20, ~252 s/epoch) finishes ~13:30, i.e. after the wake turn.
# This watcher is detached so the verdict exists for the next wake instead of being lost.
# It does NOT kill, restart or modify the trainer: it only waits on its PID and reads its log.
set -u
ROOT="/run/media/yahya/HARD DISK 4/GlassNet"
cd "$ROOT" || exit 2
PID="${1:?usage: watch_density_matched_finish.sh <trainer_pid>}"
LOG="$ROOT/lens/runs/chat/DENSITY-MATCHED-FINISH-LOG.txt"
PY="$ROOT/.venv-gpu/bin/python3"; [ -x "$PY" ] || PY=python3

echo "=== watcher start $(date '+%F %T'), waiting on trainer PID $PID ===" >> "$LOG"
# wait up to 2 hours in 30 s steps; never more than one trainer at a time
for _ in $(seq 1 240); do
    kill -0 "$PID" 2>/dev/null || break
    sleep 30
done
if kill -0 "$PID" 2>/dev/null; then
    echo "--- gave up after 2h, trainer $PID still alive $(date '+%F %T')" >> "$LOG"
    exit 4
fi
echo "--- trainer $PID exited $(date '+%F %T')" >> "$LOG"
tail -5 lens/runs/chat/DENSITY-CONCEPTS-MATCHED-S0-LOG.txt >> "$LOG"
"$PY" lens/scripts/finalize_density_matched.py >> "$LOG" 2>&1
echo "--- finalize exit=$? $(date '+%F %T')" >> "$LOG"
