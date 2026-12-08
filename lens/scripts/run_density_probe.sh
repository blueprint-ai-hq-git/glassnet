#!/usr/bin/env bash
# DENSITY CALIBRATION PROBE - two short runs to find the strength that actually sparsifies the answer layer.
#
# WHY A PROBE AND NOT THE REAL ARM. The penalised step is W <- soft(W - lr*grad, lr*lam) applied at EVERY step, so the
# shrink accumulates over ~145,000 steps: lam is not in the same units as a weight. Guessing a value and spending two
# hours on it would be how a wrong number gets published. Two epochs at two strengths cost minutes and report the sparsity
# each one actually reached, measured as the fraction of answer weights sitting at exactly zero.
set -uo pipefail
ROOT="${GLASSNET_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$ROOT" || exit 2
unset PYTHONPATH PYTHONHOME TC_CONCEPTS
export PYTHONPATH="$ROOT:$ROOT/lens/scripts:$ROOT/lens/runs/_tmp"
PY="$ROOT/.venv-gpu/bin/python3"; [ -x "$PY" ] || PY=python3
"$PY" -c "import numpy" 2>/dev/null || { echo "REFUSING: no numpy in $PY" >&2; exit 3; }
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export CHAT_DATA_DIR="$ROOT/data/chat/prepared_bpe"
LOG="$ROOT/lens/runs/chat/DENSITY-PROBE-LOG.txt"
echo "=== density calibration probe, start $(date '+%F %T') ===" >> "$LOG"

for LAM in 1e-4 1e-3; do
  TAG="densprobe_${LAM}"
  echo "--- lam=$LAM $(date '+%T')" >> "$LOG"
  nice -n 19 ionice -c 3 "$PY" lens/runs/_tmp/train_chat_prefix3_density.py --d 256 --window 64 --epochs 2 \
      --batch 32 --assistant-only --opt relgrad --opt-lr 0.4 --seed 0 --max-windows 400000 \
      --lam-concept 0.6 --lam-density "$LAM" --out "$TAG" >> "$LOG" 2>&1
  echo "--- train exit=$? for lam=$LAM $(date '+%T')" >> "$LOG"
done

"$PY" - <<'EOF' >> "$LOG" 2>&1
import glob, json, os
import numpy as np
for f in sorted(glob.glob("lens/runs/chat/densprobe_*_best.npz")):
    d = np.load(f)
    W = np.abs(d["answer.W"].astype(np.float64))
    zero = float((W == 0.0).mean())
    col = (W == 0.0).mean(axis=0)
    # how many concepts survive per word, counting only weights that are not exactly zero
    per_word = (W > 0).sum(axis=0)
    print("%s: %.2f%% of answer weights exactly zero, per-word wires median %d (of %d), words with <=3 wires: %d"
          % (os.path.basename(f), zero * 100, int(np.median(per_word)), W.shape[0], int((per_word <= 3).sum())))
EOF
echo "=== probe done $(date '+%F %T') ===" >> "$LOG"
