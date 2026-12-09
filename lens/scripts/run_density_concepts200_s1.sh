#!/usr/bin/env bash
# CON200 arm S1 - identical to S0 except it passes --density-partition.
# WHY THIS EXISTS: S0 (denscon200_s0, ep20 16:16) ran the LEGACY per-row top-200 assignment and its own
# ep20 checkpoint measures reach 4,620/6,256 = 73.85 % (in-degree 1.3427) - so S0 failed its own
# pre-registration guard ("VOID if ... reach 100 %") and was declared VOID, not resumed.
#   S0 evidence: lens/runs/chat/denscon200_s0_ep20.npz (10,253,188 bytes), W shape (42,6256), nnz 8,400.
#   Cause: lens/scripts/run_density_concepts200_s0.sh calls the trainer WITHOUT --density-partition, and the
#          flag defaults off (train_chat_prefix3_density.py:206). The partitioned assignment
#          (lens/sparse_assign.py build_partition_mask) was written and self-tested on 2026-12-09 but never wired.
# S1 is the arm the pre-registration actually describes: 8,400 wires, every word reachable, in-degree 1.34.
# PRE-REGISTERED (unchanged, GlassNet/lens/runs/PLANS.md 416.G415 / 421.C3):
#   ASST >= 50.0 %  -> one concept per word is cheap (<= 8.7 pts below the 47.6 % arms)
#   ASST <= 35.0 %  -> it costs >= 23.7 pts even at 100 % reach; withdraw "wires a reader can follow"
#   35 < ASST < 50  -> publish the curve, fund m = 500 (in-degree 3.35) as the knee locator
# VOID if its own checkpoint does not measure in-degree 1.34 +- 0.05 and reach 100 %.
set -u
ROOT="/run/media/yahya/HARD DISK 4/GlassNet"
cd "$ROOT" || exit 2
unset PYTHONPATH PYTHONHOME TC_CONCEPTS
export PYTHONPATH="$ROOT:$ROOT/lens/scripts:$ROOT/lens/runs/_tmp"
export TC_CONCEPTS=chat_concepts_wide_all
PY="$ROOT/.venv-gpu/bin/python3"; [ -x "$PY" ] || PY=python3
"$PY" -c "import numpy" 2>/dev/null || { echo "REFUSING: no numpy in $PY" >&2; exit 3; }
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3
export CHAT_DATA_DIR="$ROOT/data/chat/prepared_bpe"
LOG="$ROOT/lens/runs/chat/DENSITY-CONCEPTS200-S1-LOG.txt"
{
  echo "=== CON200-PARTITION arm S1, start $(date '+%F %T') ==="
  echo "=== this arm passes --density-partition (S0 did not; S0 VOID at 73.85 % reach on its ep20 ckpt) ==="
  echo "=== prediction before launch: reach 100 %, in-degree 1.34, ASST 32-42 %, names 18-34 of 40, b 0.70-0.95 ==="
} >> "$LOG"
nice -n 19 ionice -c 3 "$PY" lens/runs/_tmp/train_chat_prefix3_density.py --d 256 --window 64 --epochs 30 \
    --batch 32 --assistant-only --opt relgrad --opt-lr 0.4 --seed 0 --max-windows 400000 \
    --lam-concept 0.6 --density-topk-concepts 200 --density-partition --out denscon200_s1 >> "$LOG" 2>&1
echo "--- train exit=$? $(date '+%F %T')" >> "$LOG"
LAST=$(ls -1t "$ROOT"/lens/runs/chat/denscon200_s1_ep*.npz 2>/dev/null | head -1)
if [ -n "${LAST:-}" ]; then
  "$PY" - "$LAST" >> "$LOG" 2>&1 <<'PY'
import sys, os, time, numpy as np
ck = sys.argv[1]
z = np.load(ck, allow_pickle=True); W = np.asarray(z["answer.W"]); nz = W != 0
r = int(nz.any(0).sum())
print("--- final census from %s (%d bytes) at %s" % (os.path.basename(ck), os.path.getsize(ck), time.strftime("%F %T")))
print("--- shape %s nnz %d in-degree %.4f reach %d/%d = %.2f %%"
      % (W.shape, int(nz.sum()), nz.sum()/float(W.shape[1]), r, W.shape[1], 100.0*r/W.shape[1]))
PY
fi
