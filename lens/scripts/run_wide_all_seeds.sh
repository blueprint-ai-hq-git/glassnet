#!/usr/bin/env bash
# REPLICATE THE WIDENED ARM ON SEEDS 1 AND 2 - pre-registered 2026-12-06 14:48, before seed 0 finished.
#
# WHY: one seed is not a result. Seed 0 of the 43-slot arm passed the 57.0 bar early and at epoch 20 reached 61.38%,
# which is above the plain control's best single seed (59.47) - a claim that big needs the other two seeds before any
# of it goes on the page.
#
# PRE-REGISTERED BAR (written before these seeds existed):
#   PASS : three-seed final-epoch mean >= 57.0% AND every seed beats its own 26-slot counterpart
#          (seed 1 55.33, seed 2 55.86).
#   FAIL : otherwise, and then the widening claim is WITHDRAWN from the page rather than softened.
#   INVALID: any seed that does not reach epoch 30.
# Nothing else changes while these run: same data, same flags, same module, only --seed differs.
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
LOG="$ROOT/lens/runs/chat/WIDEALL-REPL-LOG.txt"
echo "=== widened arm replication, seeds 1 and 2, start $(date '+%F %T') ===" >> "$LOG"
echo "--- bar: 3-seed mean >= 57.0% AND each seed beats its 26-slot counterpart (s1 55.33, s2 55.86)" >> "$LOG"

for S in 1 2; do
    OUT="ours30wide_s${S}"
    if [ -f "$ROOT/lens/runs/chat/${OUT}_history.jsonl" ]; then
        echo "--- $OUT already exists, not overwriting (provenance rule); skipping seed $S" >> "$LOG"
        continue
    fi
    echo "--- seed $S start $(date '+%F %T')" >> "$LOG"
    nice -n 19 ionice -c 3 "$PY" lens/runs/_tmp/train_chat_prefix3.py --d 256 --window 64 --epochs 30 \
        --batch 32 --assistant-only --opt relgrad --opt-lr 0.4 --seed "$S" --max-windows 400000 \
        --lam-concept 0.6 --out "$OUT" >> "$LOG" 2>&1
    echo "--- seed $S exit=$? $(date '+%F %T')" >> "$LOG"
done

"$PY" - <<'EOF' >> "$LOG" 2>&1
import json, os, statistics as st
P = os.environ.get("GLASSNET_ROOT") or os.getcwd()
C = P + "/lens/runs/chat"
ref = {1: 55.33, 2: 55.86}
rows, fins = [], {}
for s in (0, 1, 2):
    f = "%s/ours30wide_s%d_history.jsonl" % (C, s)
    if not os.path.exists(f):
        print("seed %d: NO HISTORY" % s); continue
    h = [json.loads(x) for x in open(f) if x.strip()]
    fins[s] = h[-1]
    rows.append(h[-1]["val_asst_acc"] * 100)
    print("seed %d: final epoch %d, %.2f%%" % (s, h[-1]["epoch"], h[-1]["val_asst_acc"] * 100))
short = [s for s in fins if fins[s]["epoch"] < 30]
if short:
    print("NO VERDICT: seeds %s stopped before epoch 30" % short)
elif len(rows) == 3:
    mean = st.mean(rows)
    better = all(fins[s]["val_asst_acc"] * 100 > ref[s] for s in (1, 2))
    print("three-seed mean %.2f%% (spread %.2f) | each seed beats its 26-slot counterpart: %s"
          % (mean, st.stdev(rows), better))
    print("BAR 57.0 and per-seed -> " + ("PASS" if (mean >= 57.0 and better) else "FAIL, withdraw the claim"))
else:
    print("NO VERDICT: only %d of 3 seeds complete" % len(rows))
EOF
echo "=== COMPLETE $(date '+%F %T') ===" >> "$LOG"
