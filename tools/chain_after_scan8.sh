#!/bin/bash
# Hand run 8's slot to run 9 the moment run 8's trainer exits, so the machine never idles waiting for a wake.
# Two safety rules: never start while any trainer is running, and never start twice.
unset PYTHONPATH PYTHONHOME
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
LOG="/run/media/yahya/HARD DISK 4/GlassNet/lens/runs/CHAIN-SCAN8-9.log"
echo "$(date '+%F %T') watcher start: waiting for train_scan8.py to exit" >> "$LOG"
for i in $(seq 1 240); do
  if ! pgrep -f "train_scan8.py" >/dev/null 2>&1; then
    sleep 5
    if pgrep -f "train_scan9.py" >/dev/null 2>&1; then
      echo "$(date '+%F %T') run 9 already running, not starting a second" >> "$LOG"
      exit 0
    fi
    echo "$(date '+%F %T') run 8 gone, launching run 9 (readout normalisation)" >> "$LOG"
    bash "/run/media/yahya/HARD DISK 4/GlassNet/lens/scripts/run_scan9.sh"
    echo "$(date '+%F %T') run 9 finished rc=$?" >> "$LOG"
    exit 0
  fi
  sleep 30
done
echo "$(date '+%F %T') watcher timed out after 2 hours without run 8 exiting" >> "$LOG"
