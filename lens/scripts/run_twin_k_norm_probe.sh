#!/usr/bin/env bash
# run_twin_k_norm_probe.sh - CPU-only inference probe (nice 19, ionice c3), read-only ckpt.
set -u
cd "$(dirname "$0")/../.."
PY=/home/yahya/hermes-env/bin/python
[ -x "$PY" ] || PY=python3
OUT=lens/runs/TWIN-K-NORM-PROBE.log
nice -n 19 ionice -c 3 "$PY" lens/scripts/twin_k_norm_probe.py > "$OUT" 2>&1
RC=$?
echo "RC=$RC" >> "$OUT"
exit $RC
