#!/usr/bin/env bash
# MOE-V3 b08 arm A3: CPU-only end-of-arm report, queued 2027-01-01 13:20.
# WHY: A3 is the LAST item in QUEUE-MACHINE.txt; when it finishes nothing else is queued,
# so without this the end-of-arm numbers only exist after the next agent wake.
# This waits for part2/runs/MOE-V3B08A3-DONE (written by continue_moe_v3_b08_a3.sh),
# then runs the two read-only checkers and writes lens/runs/MOE-V3B08A3-FINAL.txt.
# No training, no GPU, nothing deleted.
set -u
ROOT="/run/media/yahya/HARD DISK 4/GlassNet"
cd "$ROOT" || exit 2

DONE=part2/runs/MOE-V3B08A3-DONE
OUT=lens/runs/MOE-V3B08A3-FINAL.txt
MARK=lens/runs/MOE-V3B08A3-FINAL-DONE
CHECK=lens/runs/MOE-V3B08A3-CHECK.txt
TREND=lens/runs/MOE-V3B08A3-TREND.txt

waited=0
while [ ! -f "$DONE" ] && [ "$waited" -lt 10800 ]; do
  sleep 60
  waited=$((waited + 60))
done

{
  echo "MOE-V3 b08 A3 FINAL REPORT  $(date '+%Y-%m-%d %H:%M:%S IST')"
  echo "waited ${waited}s for $DONE; marker present: $([ -f "$DONE" ] && echo yes || echo no)"
  echo
  echo "===== lens/scripts/check_moe_v3_a3.py ====="
  nice -n 19 ionice -c 3 /usr/bin/python3 lens/scripts/check_moe_v3_a3.py 2>&1
  echo
  echo "===== lens/scripts/diag_moe_v3_a3_trend.py ====="
  nice -n 19 ionice -c 3 /usr/bin/python3 lens/scripts/diag_moe_v3_a3_trend.py 2>&1
  echo
  echo "===== checkpoints ====="
  stat -c '%n %s bytes %y' lens/runs/roll-MOE-V3B08-A3/best.pt lens/runs/roll-MOE-V3B08-A3/latest.pt 2>&1
  wc -l lens/runs/roll-MOE-V3B08-A3/xray.jsonl 2>&1
  echo
  echo "written by: lens/scripts/run_moe_v3_a3_final_report.sh"
} > "$OUT" 2>&1

touch "$MARK"
echo "OUTCOME: MOE_V3B08A3_FINAL_REPORT_DONE -> $OUT"
