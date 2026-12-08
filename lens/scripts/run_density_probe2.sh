#!/usr/bin/env bash
# DENSITY CALIBRATION v2 - the first probe found the units were wrong, not the penalty.
#
# WHAT CHANGED. With t = lr*lam, lam=1e-3 shrank the answer layer by 4.46 weight units per epoch against a mean |w| of 1.13,
# which zeroed 96.18% of it and left a median of 0 wires per word - total collapse, and the same lam meant something
# different at 2 epochs than at 30. --lam-density is now a BUDGET in units of the initial mean |answer.W| spread across the
# whole run, so it is comparable between probes and the real arm. This probe sweeps the budget with a matched lam=0 control.
set -uo pipefail
ROOT="${GLASSNET_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$ROOT" || exit 2
unset PYTHONPATH PYTHONHOME TC_CONCEPTS
export PYTHONPATH="$ROOT:$ROOT/lens/scripts:$ROOT/lens/runs/_tmp"
PY="$ROOT/.venv-gpu/bin/python3"; [ -x "$PY" ] || PY=python3
"$PY" -c "import numpy" 2>/dev/null || { echo "REFUSING: no numpy in $PY" >&2; exit 3; }
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export CHAT_DATA_DIR="$ROOT/data/chat/prepared_bpe"
LOG="$ROOT/lens/runs/chat/DENSITY-PROBE2-LOG.txt"
echo "=== density budget probe v2, start $(date '+%F %T') ===" >> "$LOG"

for LAM in 0 0.5 1.0 2.0; do
  TAG="densb_${LAM}"
  echo "--- budget=$LAM $(date '+%T')" >> "$LOG"
  nice -n 19 ionice -c 3 "$PY" lens/runs/_tmp/train_chat_prefix3_density.py --d 256 --window 64 --epochs 2 \
      --batch 32 --assistant-only --opt relgrad --opt-lr 0.4 --seed 0 --max-windows 400000 \
      --lam-concept 0.6 --lam-density "$LAM" --out "$TAG" >> "$LOG" 2>&1
  echo "--- train exit=$? for budget=$LAM $(date '+%T')" >> "$LOG"
done

"$PY" - <<'EOF' >> "$LOG" 2>&1
import glob, os
import numpy as np
print("\nbudget | answer weights exactly zero | wires per word (median) | words <=3 | best masked acc")
for f in sorted(glob.glob("lens/runs/chat/densb_*_best.npz")):
    d = np.load(f)
    W = np.abs(d["answer.W"].astype(np.float64))
    per_word = (W > 0).sum(axis=0)
    hist = f.replace("_best.npz", "_history.jsonl")
    acc = None
    if os.path.exists(hist):
        import json
        rows = [json.loads(l) for l in open(hist) if l.strip()]
        accs = [r.get("val_asst_acc") for r in rows if r.get("val_asst_acc") is not None]
        acc = max(accs) if accs else None
    print("%-6s | %6.2f%% | %3d of %d | %5d | %s" % (os.path.basename(f).replace("densb_","").replace("_best.npz",""),
          (W == 0.0).mean()*100, int(np.median(per_word)), W.shape[0], int((per_word <= 3).sum()),
          ("%.2f%%" % (acc*100)) if acc else "n/a"))
EOF
echo "=== probe v2 done $(date '+%F %T') ===" >> "$LOG"
