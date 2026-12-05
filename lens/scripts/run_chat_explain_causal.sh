#!/usr/bin/env bash
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"   # resolved from this file, no machine path
# Is chat explain() causal? Ablate the concepts explain() names vs random concepts.
# Predictions: lens/runs/CHAT-EXPLAIN-CAUSAL-PREDICTIONS.txt (written before this ran). Inference only.
set -uo pipefail
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
OUT=lens/runs/CHAT-EXPLAIN-CAUSAL-RUN.txt
: > "$OUT"
if pgrep -x sober >/dev/null || pgrep -x RobloxPlayer >/dev/null || pgrep -x cs2 >/dev/null; then
  echo "SKIP: a game is running" | tee -a "$OUT"; exit 0
fi
taskset -c 2,3 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/chat_explain_causal.py \
  --ckpt lens/runs/chat/exposure_d512_e9_s0_best.npz --windows 200 --topk 3 --random-draws 20 \
  --out lens/runs/CHAT-EXPLAIN-CAUSAL.txt >> "$OUT" 2>&1
rc=$?
echo "rc=$rc" | tee -a "$OUT"
[ "$rc" -eq 0 ] && echo "EXPLAIN-CAUSAL COMPLETE" | tee -a "$OUT"
