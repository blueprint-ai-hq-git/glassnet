#!/usr/bin/env bash
# GLASSNET DRIVER - makes sure the machine is NEVER idle with legitimate work available.
#
# WHY THIS EXISTS (2026-11-22 15:25): the chain runs ONE work script and then wakes the agent. So any turn where the agent does work
# INLINE instead of launching a script leaves the machine doing nothing indefinitely - which is exactly what happened today (a whole
# hour passed with only the freeze watchdog alive). This driver closes that hole: it is a permanent service that always knows the next
# queued item and starts it, and if the queue is empty it says so in a heartbeat instead of dying silently.
#
# RULES IT OBEYS (the project's own):
#   * one job at a time: it refuses to start anything while a trainer is alive (the chain has its own guard as well)
#   * never re-runs a finished item: every item names a marker file; if the marker exists the item is skipped
#   * never invents work: an empty queue means heartbeat, not improvisation
#   * honours lens/runs/STOP: while that file exists, nothing is launched
#   * every launch goes through glassnet_chain.sh, so a finish wakes the agent
set -uo pipefail
unset PYTHONPATH PYTHONHOME
ROOT="/run/media/yahya/HARD DISK 4/GlassNet"
CHAIN="/home/yahya/.local/bin/glassnet_chain.sh"
QUEUE="$ROOT/lens/runs/QUEUE-MACHINE.txt"
LOG="$ROOT/lens/runs/QUEUE-DRIVER.log"
HEARTBEAT_EVERY=300

log() { echo "$(date '+%F %T') | $*" >> "$LOG"; }
# VISIBLE STATUS (2026-11-22 18:52): the driver was alive and heartbeating for three and a half hours, but nothing said so anywhere a
# person would look, so it read as "dead". This file is rewritten on every loop and names the state in one line.
status() { printf '%s | %s | queue pending: %s | %s\n' "$(date '+%F %T')" "$1" "$2" "$3" > "$ROOT/lens/runs/QUEUE-STATUS.txt"; }

log "driver started (pid $$)"
while true; do
  cd "$ROOT" || { log "cannot cd to $ROOT"; sleep 60; continue; }

  if [ -f "$ROOT/lens/runs/STOP" ]; then
    log "STOP file present - holding"
    sleep 60; continue
  fi

  live=$(pgrep -cf '^[^ ]*python3 -u (lens|tools)/' 2>/dev/null || true)
  live=${live:-0}
  if [ "$live" -gt 0 ]; then
    sleep 20; continue
  fi

  picked=""
  while IFS='|' read -r script label marker; do
    case "$script" in ''|'#'*) continue;; esac
    [ -n "${marker:-}" ] && [ -f "$ROOT/$marker" ] && continue
    if [ ! -f "$ROOT/$script" ]; then
      log "QUEUE ERROR: $script does not exist - skipping this item, not inventing a substitute"
      continue
    fi
    picked="$script|$label"
    break
  done < "$QUEUE"

  if [ -z "$picked" ]; then
    log "heartbeat: queue empty, nothing legitimate to launch (waiting ${HEARTBEAT_EVERY}s)"
    status "IDLE - queue empty" "0" "add an item to lens/runs/QUEUE-MACHINE.txt"
    sleep "$HEARTBEAT_EVERY"; continue
  fi

  script="${picked%%|*}"; label="${picked##*|}"
  pending=$(grep -vcE '^#|^$' "$QUEUE" 2>/dev/null || echo 0)
  status "RUNNING $label" "$pending" "$script"
  log "launching $script as label '$label' through the chain"
  bash "$CHAIN" "$script" "$label" >> "$LOG" 2>&1
  log "chain returned for '$label' (rc=$?)"
  sleep 5
done
