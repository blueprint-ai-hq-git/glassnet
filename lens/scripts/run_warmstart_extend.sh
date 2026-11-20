#!/usr/bin/env bash
# Does the 0.024-nat gain GROW with training? Pre-registered in docs/history/PAIRED-RESOLUTION.md: the shipped model needed ~17,000 steps, this arm has had two
# passes, so the honest question is whether the gain is still climbing. Resumes from pass 2 and runs four more passes, evaluating PAIRED over 200 held-out windows
# with a bootstrap interval every pass, so the answer is a curve rather than a single endpoint.
# Falsifier, fixed before launch: if the paired gain does not exceed the pass-2 value (-0.02623) by the end, the gain is saturated and the block is not earning
# its 15.2M parameters.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
OUT=lens/runs/WARMSTART-EXTEND.txt
: > "$OUT"
echo "=== warm-start EXTEND start $(date '+%H:%M') | resume pass2, 4 passes x 2000 distinct windows, batch 8, lr 1e-4, paired 200-window eval ===" | tee -a "$OUT"
taskset -c 4,5,6,7 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/train_warmstart.py \
  --tag extend --resume lens/runs/chat/warmstart_pass2.npz --passes 4 --pass-windows 2000 --batch 8 --lr 1e-4 --clip 1.0 --paired-eval \
  --out lens/runs/WARMSTART-EXTEND-RAW.txt 2>&1 \
  | grep --line-buffered -E "RESUMED|PAIRED|paired|PASS|VERDICT|checkpoint|Error|error|Traceback" | tee -a "$OUT"
rc=${PIPESTATUS[0]}
if [ "$rc" -ne 0 ]; then echo "EXTEND ARM FAILED rc=$rc" | tee -a "$OUT"; exit 1; fi
echo "WARMSTART-EXTEND COMPLETE $(date '+%H:%M')" | tee -a "$OUT"
