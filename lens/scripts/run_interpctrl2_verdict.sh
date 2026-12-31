#!/bin/bash
# run_interpctrl2_verdict.sh - 2026-12-31 10:0x: CPU-only follow-up to interpctrl2.
# Re-grades lens/runs/interpctrl2_{final,best}_*.txt raw eval logs and scores the bets in
# lens/runs/INTERPCTRL2-PREDICTIONS.txt -> lens/runs/INTERPCTRL2-VERDICT.txt.
# No weights, no checkpoints, no GPU. Queued AFTER interpctrl2 so its inputs exist.
set -uo pipefail
export PATH="/usr/local/bin:/usr/bin:/bin:$HOME/.local/bin"
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
PY=/home/yahya/hermes-env/bin/python
nice -n 19 ionice -c 3 python3 -u lens/scripts/interpctrl2_verdict.py
RC=$?
echo "interpctrl2_verdict rc=$RC"
[ "$RC" -eq 0 ] && echo "OUTCOME: INTERPCTRL2_VERDICT_DONE"
exit "$RC"
