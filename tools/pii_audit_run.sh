#!/bin/bash
# Continuous privacy audit. Runs the keyword pass always; the independent brain is asked only about
# candidates, so a clean tree costs about a second. Confirmed hits are removed, and the run is logged.
# This is the "always checking" half of the safety net; tools/reopen_public.sh is the gate before publishing.
unset PYTHONPATH PYTHONHOME
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
"/run/media/yahya/HARD DISK 4/GlassNet/tools/pulse_guard.sh"
TS=$(date '+%Y-%m-%d %H:%M:%S')
LOG="/run/media/yahya/HARD DISK 4/GlassNet/lens/runs/PII-AUDIT.log"
{ echo "--- $TS ---"
  .venv-gpu/bin/python3 tools/pii_audit_llm.py --path /home/yahya/glassnet-public-prep --apply --json /tmp/pii_audit.json
  echo "exit=$?"
} >> "$LOG" 2>&1
