#!/usr/bin/env bash
# CAPACITY-MATCHED CONTROL FOR THE WIDENING RESULT.
#
# THE PROBLEM. The 43-slot arm beat the 26-slot arm by 8.32 points on seed 0 - but it also carries 362,256 more parameters
# (+16.49%: concept.W +262,144, answer.W +100,096, concept.b +16). So that gain conflates "42 concept DEFINITIONS" with
# "16.5% more capacity". Until those separate, the widening claim means less than it appears to.
#
# THIS ARM. Same 26 concepts, same lam_concept 0.6, same data and epochs - only the width rises 256 -> 302 so the parameter
# count lands within 1% of the 43-slot arm's 2,558,714 (predicted 2,560,778). The achieved count is checked before any
# verdict is read; drift past 1% makes the arm INVALID rather than merely disappointing.
#
# PRE-REGISTERED READINGS (written 2026-12-06 18:35, before this arm existed):
#   A CAPACITY EXPLAINS IT : matched 26-slot reaches >= 61.0% (within 2.8 of 63.81) -> the extra names bought nothing but size.
#   B THE NAMES CARRY IT   : matched 26-slot is <= 57.5% (still >= 4.2 behind) -> the definitions themselves moved the number.
#   INCONCLUSIVE           : anything between 57.5% and 61.0%.
set -uo pipefail
ROOT="${GLASSNET_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$ROOT" || exit 2
unset PYTHONPATH PYTHONHOME TC_CONCEPTS
export PYTHONPATH="$ROOT:$ROOT/lens/scripts:$ROOT/lens/runs/_tmp"
PY="$ROOT/.venv-gpu/bin/python3"; [ -x "$PY" ] || PY=python3
"$PY" -c "import numpy" 2>/dev/null || { echo "REFUSING: no numpy in $PY" >&2; exit 3; }
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export CHAT_DATA_DIR="$ROOT/data/chat/prepared_bpe"
LOG="$ROOT/lens/runs/chat/WIDE-MATCHED-LOG.txt"
echo "=== capacity-matched control: 26 concepts, d=302, lam 0.6, seed 0, start $(date '+%F %T') ===" >> "$LOG"

nice -n 19 ionice -c 3 "$PY" lens/runs/_tmp/train_chat_prefix3.py --d 302 --window 64 --epochs 30 \
    --batch 32 --assistant-only --opt relgrad --opt-lr 0.4 --seed 0 --max-windows 400000 \
    --lam-concept 0.6 --out "ours30widecap_s0" >> "$LOG" 2>&1
echo "--- train exit=$? $(date '+%F %T')" >> "$LOG"

"$PY" - <<'EOF' >> "$LOG" 2>&1
import json, os
import numpy as np
P = os.environ.get("GLASSNET_ROOT") or os.getcwd()
C = P + "/lens/runs/chat"
TARGET = 2558714
ck = C + "/ours30widecap_s0_best.npz"
if not os.path.exists(ck):
    print("NO VERDICT: no checkpoint written"); raise SystemExit
d = np.load(ck, allow_pickle=False)
tot = sum(int(d[k].size) for k in d.files if hasattr(d[k], "shape") and d[k].size > 1)
print("achieved param count {} against target {} ({:+.2f}%)".format(tot, TARGET, 100.0 * (tot - TARGET) / TARGET))
if abs(tot - TARGET) / TARGET > 0.01:
    print("INVALID: capacity match drifted past 1% - this arm cannot answer the question"); raise SystemExit
h = [json.loads(x) for x in open(C + "/ours30widecap_s0_history.jsonl") if x.strip()]
last = h[-1]
print("final epoch {}, {:.2f}% by-position".format(last["epoch"], last["val_asst_acc"] * 100))
if last["epoch"] < 30:
    print("NO VERDICT: stopped at epoch {}".format(last["epoch"]))
else:
    v = last["val_asst_acc"] * 100
    if v >= 61.0:   print("READING A: capacity explains the gain (matched-size 26 slots reach {:.2f}%)".format(v))
    elif v <= 57.5: print("READING B: the 42 names carry it (matched-size 26 slots only reach {:.2f}%)".format(v))
    else:           print("INCONCLUSIVE: {:.2f}% sits between the two readings".format(v))
EOF
echo "=== COMPLETE $(date '+%F %T') ===" >> "$LOG"
