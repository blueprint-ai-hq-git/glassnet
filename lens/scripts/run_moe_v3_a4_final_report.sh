#!/usr/bin/env bash
# MOE-V3 b08 arm A4: CPU-only end-of-arm report, queued 2027-01-01 20:18.
# WHY: A4 is the LAST item in QUEUE-MACHINE.txt; when it finishes nothing else is queued,
# so without this the end-of-arm numbers only exist after the next agent wake.
# Same shape as lens/scripts/run_moe_v3_a3_final_report.sh; the two checkers are the
# A4 copies of the A3 ones (paths -> part2/runs/moe_v3_b08_a4_train.log and
# lens/runs/roll-MOE-V3B08-A4, END_STEP 59999, previous-arm comparison = A3 best 4.9416).
# This waits for part2/runs/MOE-V3B08A4-DONE (written by continue_moe_v3_b08_a4.sh),
# then runs the two read-only checkers and writes lens/runs/MOE-V3B08A4-FINAL.txt.
# No training, no GPU, nothing deleted.
set -u
ROOT="/run/media/yahya/HARD DISK 4/GlassNet"
cd "$ROOT" || exit 2

DONE=part2/runs/MOE-V3B08A4-DONE
OUT=lens/runs/MOE-V3B08A4-FINAL.txt
MARK=lens/runs/MOE-V3B08A4-FINAL-DONE
CHECK=lens/runs/MOE-V3B08A4-CHECK.txt
TREND=lens/runs/MOE-V3B08A4-TREND.txt

# 2027-01-01 20:35: the wait cap was 10800 s (3 h, copied from the A3 script). A4 needs
# ~7 h more (step 44500/60000 at 20:32, ~1.63 s/step, elapsed 20486 s), so a 3 h cap would
# have expired while A4 was still training and the checkers would have written an
# INCOMPLETE log out as "FINAL". Cap raised to 43200 s (12 h) and the script now FAILS
# CLOSED: if the marker is still absent at the cap, it exits 3 without writing FINAL.txt
# or the FINAL-DONE marker, so a partial arm can never be published as final.
waited=0
while [ ! -f "$DONE" ] && [ "$waited" -lt 43200 ]; do
  sleep 60
  waited=$((waited + 60))
done

if [ ! -f "$DONE" ]; then
  echo "MOE-V3 b08 A4 FINAL REPORT NOT WRITTEN: $DONE absent after waiting ${waited}s ($(date '+%Y-%m-%d %H:%M:%S IST')); A4 still running or died without a marker."
  echo "OUTCOME: MOE_V3B08A4_FINAL_NOT_READY"
  exit 3
fi

{
  echo "MOE-V3 b08 A4 FINAL REPORT  $(date '+%Y-%m-%d %H:%M:%S IST')"
  echo "waited ${waited}s for $DONE; marker present: $([ -f "$DONE" ] && echo yes || echo no)"
  echo
  echo "===== lens/scripts/check_moe_v3_a4.py ====="
  nice -n 19 ionice -c 3 /usr/bin/python3 lens/scripts/check_moe_v3_a4.py 2>&1
  echo
  echo "===== lens/scripts/diag_moe_v3_a4_trend.py ====="
  nice -n 19 ionice -c 3 /usr/bin/python3 lens/scripts/diag_moe_v3_a4_trend.py 2>&1
  echo
  echo "===== checkpoints ====="
  stat -c '%n %s bytes %y' lens/runs/roll-MOE-V3B08-A4/best.pt lens/runs/roll-MOE-V3B08-A4/latest.pt 2>&1
  wc -l lens/runs/roll-MOE-V3B08-A4/xray.jsonl 2>&1
  echo
  echo "written by: lens/scripts/run_moe_v3_a4_final_report.sh"
} > "$OUT" 2>&1

touch "$MARK"
echo "OUTCOME: MOE_V3B08A4_FINAL_REPORT_DONE -> $OUT"
