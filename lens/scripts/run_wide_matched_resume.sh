#!/usr/bin/env bash
# RESUME THE CAPACITY-MATCHED CONTROL from epoch 14 (stopped at his request on 2026-12-06 20:52).
# Same arm, same flags, same readings A/B - only continues where it stopped, into a NEW filename so the stopped
# run's artefacts stay untouched (provenance rule: a re-run writes beside the old file, never over it).
set -uo pipefail
ROOT="${GLASSNET_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$ROOT" || exit 2
unset PYTHONPATH PYTHONHOME TC_CONCEPTS
export PYTHONPATH="$ROOT:$ROOT/lens/scripts:$ROOT/lens/runs/_tmp"
PY="$ROOT/.venv-gpu/bin/python3"; [ -x "$PY" ] || PY=python3
"$PY" -c "import numpy" 2>/dev/null || { echo "REFUSING: no numpy in $PY" >&2; exit 3; }
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export CHAT_DATA_DIR="$ROOT/data/chat/prepared_bpe"
LOG="$ROOT/lens/runs/chat/WIDE-MATCHED-RESUME-LOG.txt"
CK="$ROOT/lens/runs/chat/ours30widecap_s0_ep14.npz"
[ -f "$CK" ] || { echo "REFUSING: resume checkpoint missing: $CK" >> "$LOG"; exit 4; }
echo "=== capacity-matched control RESUMED from epoch 14, start $(date '+%F %T') ===" >> "$LOG"

nice -n 19 ionice -c 3 "$PY" lens/runs/_tmp/train_chat_prefix3.py --d 302 --window 64 --epochs 30 \
    --batch 32 --assistant-only --opt relgrad --opt-lr 0.4 --seed 0 --max-windows 400000 \
    --lam-concept 0.6 --out "ours30widecap_s0_res" \
    --resume "$CK" --resume-ep 14 >> "$LOG" 2>&1
echo "--- train exit=$? $(date '+%F %T')" >> "$LOG"

"$PY" - <<'EOF' >> "$LOG" 2>&1
import json, os
import numpy as np
P = os.environ.get("GLASSNET_ROOT") or os.getcwd()
C = P + "/lens/runs/chat"
TARGET = 2558714
ck = C + "/ours30widecap_s0_res_best.npz"
if not os.path.exists(ck):
    print("NO VERDICT: no checkpoint written"); raise SystemExit
d = np.load(ck, allow_pickle=False)
tot = sum(int(d[k].size) for k in d.files if hasattr(d[k], "shape") and d[k].size > 1)
print("achieved param count {} against target {} ({:+.2f}%)".format(tot, TARGET, 100.0*(tot-TARGET)/TARGET))
if abs(tot - TARGET) / TARGET > 0.01:
    print("INVALID: capacity match drifted past 1%"); raise SystemExit
h = [json.loads(x) for x in open(C + "/ours30widecap_s0_res_history.jsonl") if x.strip()]
last = h[-1]
print("final epoch {}, {:.2f}% by-position".format(last["epoch"], last["val_asst_acc"]*100))
if last["epoch"] < 30:
    print("NO VERDICT: stopped at epoch {}".format(last["epoch"]))
else:
    v = last["val_asst_acc"] * 100
    if v >= 61.0:   print("READING A: capacity explains the gain (matched-size 26 slots reach {:.2f}%)".format(v))
    elif v <= 57.5: print("READING B: the 42 names carry it (matched-size 26 slots only reach {:.2f}%)".format(v))
    else:           print("INCONCLUSIVE: {:.2f}% sits between the two readings".format(v))
EOF
echo "=== COMPLETE $(date '+%F %T') ===" >> "$LOG"
