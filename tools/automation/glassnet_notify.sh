#!/usr/bin/env bash
# GLASSNET NOTIFY - one short Telegram message every time a job ends, sent by the MACHINE.
#
# WHY (2026-11-22 19:25): the chain only ever messaged Yahya when the AGENT crashed. On success it relied on the agent to send its own
# message, and for several jobs in a row the agent did the work and ended its turn without sending anything - so from his side the whole
# system looked dead and he had to come and ask. A notification that depends on an agent remembering to send it is not a notification.
# This runs from the chain itself, unconditionally, and needs no model - only the bot token.
#
# Usage: glassnet_notify.sh <label> <rc> <outlog> [extra]
set -uo pipefail
HERMES="/home/yahya/.hermes/hermes-agent/venv/bin/hermes"
ROOT="/run/media/yahya/HARD DISK 4/GlassNet"
CHAT="telegram:8697610764"
LABEL="${1:-job}"; RC="${2:-?}"; OUTLOG="${3:-}"; EXTRA="${4:-}"

# the one result line that matters, if the job printed one
RESULT=""
if [ -n "$OUTLOG" ] && [ -f "$OUTLOG" ]; then
  RESULT=$(grep -hoE '(OUTCOME: [A-Z_ ]+|RESULT[^|]*|[0-9]+ of [0-9]+ concepts[^,]*|accuracy [0-9.]+%|reason stated correctly = [0-9.]+%)' "$OUTLOG" 2>/dev/null | tail -1 | cut -c1-90)
fi
# BUG FIXED (2026-11-22 19:27): this named the FIRST queue line even when its marker already existed, announcing a job that had already
# finished ("next: cuehonesty" right after cuehonesty completed). It now names the first item whose marker is ABSENT.
NEXT=""
while IFS='|' read -r _script _label _marker; do
  case "$_script" in ''|'#'*) continue;; esac
  [ -n "${_marker:-}" ] && [ -f "$ROOT/$_marker" ] && continue
  NEXT="$_label"; break
done < "$ROOT/lens/runs/QUEUE-MACHINE.txt"

if [ "$RC" = "0" ]; then STATUS="finished"; else STATUS="FAILED rc=$RC"; fi
MSG="GlassNet: $LABEL $STATUS"
[ -n "$RESULT" ] && MSG="$MSG | $RESULT"
[ -n "$NEXT" ] && MSG="$MSG | next: $NEXT" || MSG="$MSG | queue EMPTY (add work)"
[ -n "$EXTRA" ] && MSG="$MSG | $EXTRA"
printf '%s' "$MSG" | "$HERMES" send -t "$CHAT" >/dev/null 2>&1 \
  && echo "$(date '+%F %T') notified: $MSG" >> "$ROOT/lens/runs/NOTIFY-LOG.txt" \
  || echo "$(date '+%F %T') NOTIFY FAILED: $MSG" >> "$ROOT/lens/runs/NOTIFY-LOG.txt"
