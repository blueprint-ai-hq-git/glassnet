#!/usr/bin/env bash
# Launcher for the A4 end-of-arm report waiter, started under a systemd --user transient unit
# (gn-a4-final-report) on 2027-01-01 20:38 IST so it is independent of the Hermes wake turn.
# It waits for part2/runs/MOE-V3B08A4-DONE (up to 12 h), then runs the two read-only checkers
# and writes lens/runs/MOE-V3B08A4-FINAL.txt via gs_run.sh (which also sends the notification).
# CPU-only: sleeps, then two nice-19 read-only python checks. No GPU, nothing deleted.
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 2
exec /home/yahya/.local/bin/gs_run.sh lens/scripts/run_moe_v3_a4_final_report.sh moe-v3-a4-final lens/runs/MOE-V3B08A4-FINAL-DONE >> lens/runs/A4-FINAL-report.log 2>&1
