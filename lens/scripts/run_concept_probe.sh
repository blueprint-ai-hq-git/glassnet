#!/usr/bin/env bash
# Linear probe on the concept activations. Predictions: lens/runs/CONCEPT-PROBE-PREDICTIONS.txt
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
OUT=lens/runs/CONCEPT-PROBE.txt
: > "$OUT"
if pgrep -x sober >/dev/null || pgrep -x RobloxPlayer >/dev/null || pgrep -x cs2 >/dev/null; then
  echo "SKIP: a game is running" | tee -a "$OUT"; exit 0
fi
taskset -c 2,3 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/concept_probe.py   --ckpt lens/runs/chat/exposure_d512_e9_s0_best.npz --train 20000 --test 2000   --out lens/runs/CONCEPT-PROBE-d512.json > logs/probe_d512.tmp 2>&1
rc=$?
grep -vE '^cached:' logs/probe_d512.tmp | tee -a "$OUT"
if [ "$rc" -ne 0 ]; then echo "PROBE FAILED rc=$rc" | tee -a "$OUT"; exit 1; fi
echo "CONCEPT-PROBE COMPLETE" | tee -a "$OUT"
