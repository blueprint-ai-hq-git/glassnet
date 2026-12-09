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

  # LIVE-WORKER GUARD, fixed 2026-12-09 17:36. The old line was
  #   pgrep -cf '^[^ ]*python3 -u (lens|tools)/'
  # and it could never match this project: the repo path contains spaces ("HARD DISK 4"), so
  # `^[^ ]*python3` never reaches "python3", and trainers are launched without `-u`. Measured
  # during the S1 density arm (pid 2566529, 249 % CPU): old pattern 0, truth 1 - so a non-empty
  # queue would have started a SECOND trainer over the owner's Roblox session. A looser pgrep is
  # not the fix: `python3( -u)? [^ ]*(lens|tools)/` matched 5 processes then, including an
  # always-on lens/live_view.py (would block the queue for ever) and hermes processes whose prompt
  # TEXT mentions lens/. lens/scripts/live_workers.py matches real argv script paths instead; it
  # returns 1 for the running arm and 0 for live_view.py / prompt-bearing hermes. That helper was
  # tested in the same run. NOTE: this line only takes effect when the driver next restarts - do
  # NOT restart the service while a job is running (see the lesson below; it kills the job).
  live=$(/usr/bin/python3 "$ROOT/lens/scripts/live_workers.py" 2>/dev/null || echo 0)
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
    picked="$script|$label|$marker"
    break
  done < "$QUEUE"

  if [ -z "$picked" ]; then
    log "heartbeat: queue empty, nothing legitimate to launch (waiting ${HEARTBEAT_EVERY}s)"
    status "IDLE - queue empty" "0" "add an item to lens/runs/QUEUE-MACHINE.txt"
    sleep "$HEARTBEAT_EVERY"; continue
  fi

  script="${picked%%|*}"; rest="${picked#*|}"; label="${rest%%|*}"; marker="${rest#*|}"
  pending=$(grep -vcE '^#|^$' "$QUEUE" 2>/dev/null || echo 0)
  status "RUNNING $label" "$pending" "$script"
  log "launching $script as label '$label' through the chain"
  # EVERY LAUNCH GOES THROUGH THE ALWAYS-NOTIFY WRAPPER (2026-11-23 07:30). The old line called the chain, and the chain only messaged
  # him on an agent crash - so a plain successful job finished in silence. gs_run.sh always sends one message when the job ends, success
  # or crash, with the real exit code and the job's own OUTCOME line, and it writes the done marker itself.
  nice -n 19 /home/yahya/.local/bin/gs_run.sh "$script" "$label" "$marker" >> "$LOG" 2>&1
  log "chain returned for '$label' (rc=$?)"
  sleep 5
done

# ---------------------------------------------------------------------------
# LESSON, 2026-11-30 14:33: restarting this driver KILLS the running job, because the job is a child of gs_run.sh which is a child of this loop.
# Two things went wrong today and both were mine: (1) a queued script had a NameError, and since the done marker is only written on rc 0 this loop
# simply relaunched it every heartbeat and sent the same crash message dozens of times - gs_run.sh now writes a FAILED marker after two attempts;
# (2) I "nudged" the loop by restarting it to pick up a new queue item, which killed the job that was already running and left a marker holding one
# seed and half of another. To start a queued item immediately, launch it with gs_run.sh in its own unit instead of bouncing this service, or wait
# for the heartbeat. Never restart this service while a job is running.
# ---------------------------------------------------------------------------
