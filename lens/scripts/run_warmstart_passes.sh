#!/usr/bin/env bash
# Epoch-mode warm-start arm, pre-registered in docs/history/WARMSTART-MEMORISES.md: distinct windows per pass, evaluate once per pass, report the gap per pass.
# Falsifier, fixed before launch: if the gap keeps widening and held-out does not fall, the block adds capacity that only memorises.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
OUT=lens/runs/WARMSTART-PASSES.txt
: > "$OUT"
echo "=== epoch-mode warm-start arm start $(date '+%H:%M') | 2 passes x 2000 distinct windows, batch 8, lr 1e-4, clip 1.0 ===" | tee -a "$OUT"
taskset -c 4,5,6,7 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/train_warmstart.py \
  --passes 2 --pass-windows 2000 --batch 8 --lr 1e-4 --clip 1.0 --out lens/runs/WARMSTART-PASSES-RAW.txt 2>&1 \
  | grep --line-buffered -E "PASS|BASELINE|VERDICT|EPOCH|checkpoint|Error|error" | tee -a "$OUT"
rc=${PIPESTATUS[0]}
if [ "$rc" -ne 0 ]; then echo "PASSES ARM FAILED rc=$rc" | tee -a "$OUT"; exit 1; fi
echo "WARMSTART-PASSES COMPLETE $(date '+%H:%M')" | tee -a "$OUT"
