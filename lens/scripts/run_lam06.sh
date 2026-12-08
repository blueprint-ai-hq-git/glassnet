#!/usr/bin/env bash
# FIND THE KNEE: lam_concept 0.6, seed 0, 30 epochs. Same flags as every arm in this comparison.
#
# WHY (2026-12-05). Two points on the curve are measured and they bracket the choice:
#   lam 0.3 (control) : 59.21% by-position, audit 25 of 26 concepts robust (is_a_request fails)
#   lam 1.0           : 52.02% by-position, audit 26 of 26 robust, concepts much sharper (AUROC ~0.99)
# So honesty costs 7.19 accuracy points at 1.0. If there is a cheaper price, it is between them - this arm
# asks whether 0.6 buys full honesty for noticeably less accuracy than 1.0.
#
# PRE-REGISTERED (before the run):
#   FULL HONESTY CHEAPLY   : final by-position >= 55.0% AND all 26 concepts robust
#   PARTIAL                : concepts all robust but accuracy < 55.0%
#   NO GOOD                : accuracy >= 55.0% but a concept fails to survive resampling
#   INVALID                : does not reach epoch 30
set -uo pipefail
ROOT="${GLASSNET_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$ROOT" || exit 2
unset PYTHONPATH PYTHONHOME
export PYTHONPATH="$ROOT:$ROOT/lens/scripts:$ROOT/lens/runs/_tmp"
PY="$ROOT/.venv-gpu/bin/python3"; [ -x "$PY" ] || PY=python3
"$PY" -c "import numpy" 2>/dev/null || { echo "REFUSING: no numpy in $PY" >&2; exit 3; }
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export CHAT_DATA_DIR="$ROOT/data/chat/prepared_bpe"
LOG="$ROOT/lens/runs/chat/LAM06-LOG.txt"
DONE="$ROOT/lens/runs/chat/LAM06-DONE"
rm -f "$DONE"
echo "=== lam_concept 0.6 arm, seed 0, 30 epochs, start $(date '+%F %T') ===" >> "$LOG"
echo "--- lam 0.3 control 59.21% (25/26 robust) | lam 1.0 = 52.02% (26/26 robust)" >> "$LOG"

nice -n 19 ionice -c 3 "$PY" lens/runs/_tmp/train_chat_prefix3.py --d 256 --window 64 --epochs 30 \
    --batch 32 --assistant-only --opt relgrad --opt-lr 0.4 --seed 0 --max-windows 400000 \
    --lam-concept 0.6 --out "ours30lam06_s0" >> "$LOG" 2>&1
echo "--- train exit=$? $(date '+%F %T')" >> "$LOG"

"$PY" lens/scripts/audit_checkpoint.py --ckpt lens/runs/chat/ours30lam06_s0_best.npz \
    --windows 2000 --resamples 400 >> "$LOG" 2>&1
echo "--- audit exit=$? $(date '+%F %T')" >> "$LOG"

"$PY" - >> "$LOG" 2>&1 <<'EOF'
import json, os
p = "lens/runs/chat/ours30lam06_s0_history.jsonl"
if not os.path.exists(p):
    print("INVALID: no history"); raise SystemExit(0)
h = [json.loads(l) for l in open(p) if l.strip()]
if not h or h[-1]["epoch"] < 30:
    print("INVALID: stopped at epoch %s" % (h[-1]["epoch"] if h else "none")); raise SystemExit(0)
final = h[-1]["val_asst_acc"]
print("lam 0.6 final by-position %.4f | lam 0.3 control 0.5921 | lam 1.0 0.5202 | vs control %+.4f"
      % (final, final - 0.5921))
print("VERDICT: %s" % ("FULL HONESTY CHEAPLY - at or above 55.0% with all concepts robust (check the audit above)"
                       if final >= 0.55 else "PARTIAL - below 55.0%; honesty costs %.2f points here" % (100*(0.5921-final))))
EOF

echo "=== COMPLETE $(date '+%F %T') ===" >> "$LOG"
touch "$DONE"
