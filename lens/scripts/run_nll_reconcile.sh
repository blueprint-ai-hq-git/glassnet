#!/usr/bin/env bash
# ASSISTANT-ONLY exposure-bias recompute + a per-position audit of the trainer's own validation population, to reconcile 23 nats against
# the trainer's validation perplexity of 211. Predictions: lens/runs/NLL-RECONCILE-PREDICTIONS.txt
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
OUT=lens/runs/NLL-RECONCILE.txt
: > "$OUT"
if pgrep -x cs2 >/dev/null; then echo "SKIP: cs2 is running" | tee -a "$OUT"; exit 0; fi
G="env -u PYTHONPATH -u PYTHONHOME taskset -c 0,1 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/exposure_bias_assistant_only.py"
for CK in lens/runs/chat/nodirect1024_wide60_lam1.0_data2m_e12_s0_best.npz \
          lens/runs/chat/direct1024long_s0_best.npz; do
  echo "############ assistant-only: $(basename "$CK")" | tee -a "$OUT"
  $G "$CK" 24 24 2>&1 | grep -vE '^cached:' | tee -a "$OUT"
  rc=${PIPESTATUS[0]}
  if [ "$rc" -ne 0 ]; then echo "MEASUREMENT FAILED rc=$rc" | tee -a "$OUT"; echo "NLL-RECONCILE FAILED" | tee -a "$OUT"; exit 1; fi
done
echo "=== what the trainer itself printed for these checkpoints (the number to reconcile against)" | tee -a "$OUT"
grep -hE "final VAL" logs/exposure/nodirect1024_wide60_lam1.0_data2m_e12_s0.log logs/exposure/direct1024long_s0.log 2>/dev/null | tee -a "$OUT"
echo "NLL-RECONCILE COMPLETE" | tee -a "$OUT"
