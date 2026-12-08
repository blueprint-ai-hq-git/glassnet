#!/usr/bin/env bash
# DOES WIDENING THE CONCEPT BOTTLENECK RECOVER THE 3.46 POINTS? One knob: 26 concept slots -> all 43 defined.
#
# WHY THIS ARM. Measured today (2026-12-06): real concept targets beat shuffled ones by +2.72 +-0.36 across three
# seed-matched pairs; both arms audit 25 of 25 honest names in all three seeds; and the 26 labels do not co-occur
# (phi mean -0.000, 4 of 325 pairs above 0.10). So the labels are separable and honest, and the remaining 3.46-point
# gap to the plain control is a property of the layer, not of the labels. 26 supervised slots is a narrow passage.
#
# PRE-REGISTERED (written before the run):
#   PASS  : seed 0 final by-position >= 57.0%, i.e. at least half of the 3.46-point gap recovered, with the audit
#           still reporting no concept it cannot name.
#   FAIL  : below 57.0% -> the count is not the bottleneck and the next lever is the form of the targets.
#   INVALID: not reaching epoch 30, or the trainer reporting a concept count that is not larger than 26.
set -uo pipefail
ROOT="${GLASSNET_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$ROOT" || exit 2
unset PYTHONPATH PYTHONHOME
export PYTHONPATH="$ROOT:$ROOT/lens/scripts:$ROOT/lens/runs/_tmp"
PY="$ROOT/.venv-gpu/bin/python3"; [ -x "$PY" ] || PY=python3
"$PY" -c "import numpy" 2>/dev/null || { echo "REFUSING: no numpy in $PY" >&2; exit 3; }
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export CHAT_DATA_DIR="$ROOT/data/chat/prepared_bpe"
export TC_CONCEPTS=chat_concepts_wide_all
LOG="$ROOT/lens/runs/chat/WIDEALL-LOG.txt"
echo "=== widened concept set, seed 0, lam 0.6, start $(date '+%F %T') ===" >> "$LOG"
echo "--- reference: lam 0.6 seed 0 = 55.49% (real targets) | plain control lam 0.3 = 59.02% mean | bar 57.0%" >> "$LOG"

nice -n 19 ionice -c 3 "$PY" lens/runs/_tmp/train_chat_prefix3.py --d 256 --window 64 --epochs 30 \
    --batch 32 --assistant-only --opt relgrad --opt-lr 0.4 --seed 0 --max-windows 400000 \
    --lam-concept 0.6 --out "ours30wide_s0" >> "$LOG" 2>&1 &
TPID=$!
ok=0
for i in $(seq 1 150); do
    if grep -q "concept module: chat_concepts_wide_all" "$LOG" 2>/dev/null; then ok=1; break; fi
    if ! kill -0 "$TPID" 2>/dev/null; then break; fi
    sleep 1
done
if [ "$ok" != "1" ]; then echo "--- REFUSED: trainer did not report the widened module" >> "$LOG"; kill "$TPID" 2>/dev/null; exit 6; fi
KEPT="$(grep -o 'concepts: [0-9]* kept' "$LOG" | tail -1 | grep -o '[0-9]*')"
echo "--- concept slots kept: ${KEPT:-unknown} (must exceed 26)" >> "$LOG"
wait "$TPID"; echo "--- train exit=$? $(date '+%F %T')" >> "$LOG"

"$PY" - <<'EOF' >> "$LOG" 2>&1
import json, os
P = os.environ.get("GLASSNET_ROOT") or os.getcwd()
f = P + "/lens/runs/chat/ours30wide_s0_history.jsonl"
h = [json.loads(l) for l in open(f) if l.strip()]
last = h[-1]
print("final epoch %d by-position %.4f" % (last["epoch"], last["val_asst_acc"]))
if last["epoch"] < 30:
    print("NO VERDICT: stopped at epoch %d" % last["epoch"])
else:
    v = last["val_asst_acc"] * 100
    print("BAR 57.0 -> " + ("PASS: widening recovered part of the gap" if v >= 57.0 else "FAIL: the count is not the bottleneck"))
EOF
echo "=== COMPLETE $(date '+%F %T') ===" >> "$LOG"
