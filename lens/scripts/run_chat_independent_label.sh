#!/usr/bin/env bash
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"   # resolved from this file, no machine path
# Independent-label audit: do chat concept neurons mean their names, or only their trained keyword lists?
# Predictions: lens/runs/CHAT-INDEPENDENT-LABEL-PREDICTIONS.txt (written before this ran). Inference only, no training.
set -uo pipefail
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
OUT=lens/runs/CHAT-INDEPENDENT-LABEL.txt
: > "$OUT"
if pgrep -x sober >/dev/null || pgrep -x RobloxPlayer >/dev/null || pgrep -x cs2 >/dev/null; then
  echo "SKIP: a game is running" | tee -a "$OUT"; exit 0
fi
taskset -c 2,3 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/chat_concept_independent_audit.py \
  --ckpt lens/runs/chat/exposure_d512_e9_s0_best.npz --windows 4000 --device cpu \
  --out lens/runs/CHAT-INDEPENDENT-LABEL-AUDIT.txt >> "$OUT" 2>&1
rc=$?
echo "rc=$rc" | tee -a "$OUT"
tail -3 "$OUT"
[ "$rc" -eq 0 ] && echo "INDEPENDENT-LABEL COMPLETE" | tee -a "$OUT"
