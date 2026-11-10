#!/bin/bash
# Pulse guard: the reporting timer must never be silently off. Runs from the 30-minute audit timer, so even
# after a shutdown, a manual stop, or a forgotten disable, the pulse comes back inside half an hour.
# A12-10: I disabled the wake timer for the night and forgot to re-arm it; the machine trained for three hours
# in silence. This guard exists so that failure cannot repeat.
unset PYTHONPATH PYTHONHOME
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
TS=$(date '+%Y-%m-%d %H:%M:%S')
LOG="/run/media/yahya/HARD DISK 4/GlassNet/lens/runs/PULSE-GUARD.log"
if [ -f lens/runs/STOP-NIGHT ]; then
  echo "$TS pulse guard: STOP-NIGHT present, standing down on purpose" >> "$LOG"
  exit 0
fi
state=$(systemctl --user is-active glassnet-wake.timer 2>/dev/null)
if [ "$state" != "active" ]; then
  systemctl --user enable --now glassnet-wake.timer >/dev/null 2>&1
  echo "$TS pulse guard: wake timer was '$state' -> re-enabled" >> "$LOG"
else
  echo "$TS pulse guard: pulse healthy" >> "$LOG"
fi
