#!/usr/bin/env bash
# run_anscov2_3seed_summary.sh - 3-seed cross-seed table for the WIDE (1..20) answer-coverage arm.
# WHY: lens/runs/ANSCOV2-S3-PREDICTIONS.txt names this as the decision the arm feeds -
#      "the three-seed mean+-std of clause C before anything about the interpolation split is published".
# Reads only the three per-seed gate JSONs (ANSCOV2-GATE.json, ANSCOV2-S2-GATE.json, ANSCOV2-S3-GATE.json)
# through lens/scripts/anscov_wide_seeds.py; writes lens/runs/ANSCOV2-3SEED-SUMMARY.txt. Read-only on results.
# Refuses (rc 1) if seed 3's gate JSON is not there yet, so a 2-seed table can never be marked DONE.
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
PY=/home/yahya/hermes-env/bin/python
OUT=lens/runs/ANSCOV2-3SEED-SUMMARY.txt
G3=lens/runs/ANSCOV2-S3-GATE.json
if [ ! -f "$G3" ]; then
  echo "MISSING $G3 - seed 3 gate has not run yet; refusing to write a partial summary"
  exit 1
fi
nice -n 19 ionice -c 3 $PY -u lens/scripts/anscov_wide_seeds.py > "$OUT" 2>&1
rc=$?
cat "$OUT"
echo "summary rc=$rc"
if [ "$rc" -eq 0 ]; then echo "OUTCOME: ANSCOV2_3SEED_SUMMARY_DONE"; else echo "OUTCOME: ANSCOV2_3SEED_SUMMARY_FAILED"; exit "$rc"; fi
