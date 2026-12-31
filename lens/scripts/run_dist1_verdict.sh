#!/bin/bash
# run_dist1_verdict.sh - 2026-12-31 11:3x: CPU-only follow-up to DIST1.
# Re-grades lens/runs/dist1_{final,best}_*.txt raw eval logs + lens/runs/dist1_run.log (chat CE)
# and scores the bets in lens/runs/DIST1-PREDICTIONS.txt -> lens/runs/DIST1-VERDICT.txt.
# No weights, no checkpoints, no GPU. Queued after DIST1 so its inputs exist.
# WAIT GUARD: the driver's live_workers count only sees train_* processes, so this item can be
# picked up while run_dist1.sh is still running its post-train probes. Wait (or stop early if the
# arm dies) until lens/runs/DIST1-DONE or no DIST1 process is alive, max 150 min.
set -uo pipefail
export PATH="/usr/local/bin:/usr/bin:/bin:$HOME/.local/bin"
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
DEADLINE=$(( $(date +%s) + 150*60 ))
while [ ! -f lens/runs/DIST1-DONE ]; do
  if [ "$(date +%s)" -ge "$DEADLINE" ]; then
    echo "dist1_verdict: timed out waiting for DIST1-DONE"; exit 3
  fi
  if ! pgrep -f 'train_pool.py|run_dist1.sh|probe_arith2.py|probe_chat.py|eval_speech.py' >/dev/null 2>&1; then
    echo "dist1_verdict: no DIST1 process alive and no DIST1-DONE marker - grading what exists"
    break
  fi
  sleep 15
done
nice -n 19 ionice -c 3 python3 -u lens/scripts/dist1_verdict.py
RC=$?
echo "dist1_verdict rc=$RC"
[ "$RC" -eq 0 ] && echo "OUTCOME: DIST1_VERDICT_DONE"
exit "$RC"
