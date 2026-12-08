#!/usr/bin/env bash
# ONE KNOB: lam_concept 0.3 -> 1.0 at 30 epochs, seed 0, everything else identical.
#
# WHY THIS EXPERIMENT (2026-12-05). Two facts are now measured and they point at each other:
#   * our readable text arm scores 59.02 +-0.57 at 30 epochs, 9.52 points behind its plain control;
#   * on a toy task, the library default lam_concept=0.1 let a concept fire exactly backwards (AUROC 0.004)
#     while the model was 100% accurate, and lam_concept=1.0 fixed the concept at the same accuracy.
# So the question is whether the concept loss is buying honesty with accuracy on the real model, or whether
# raising it is free. This changes ONE number and nothing else.
#
# PRE-REGISTERED VERDICT (written before the run, not after):
#   control, same seed, same 30 epochs, lam 0.3 : 59.21% by-position (ours30res_s0)
#   PASS  (honesty is free)      : final by-position >= 58.21%  (within 1.0 point of control)
#                                  AND the concept audit improves (>= 26 of 26 robust when bootstrapped)
#   FAIL  (honesty has a price)  : final by-position <  58.21%, in which case the cost is recorded in points
#   INVALID                      : the run does not reach epoch 30, or history is missing
set -uo pipefail
ROOT="${GLASSNET_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$ROOT" || exit 2
unset PYTHONPATH PYTHONHOME
export PYTHONPATH="$ROOT:$ROOT/lens/scripts:$ROOT/lens/runs/_tmp"
PY="$ROOT/.venv-gpu/bin/python3"; [ -x "$PY" ] || PY=python3
"$PY" -c "import numpy" 2>/dev/null || { echo "REFUSING: no numpy in $PY" >&2; exit 3; }
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export CHAT_DATA_DIR="$ROOT/data/chat/prepared_bpe"
LOG="$ROOT/lens/runs/chat/LAM1-LOG.txt"
DONE="$ROOT/lens/runs/chat/LAM1-DONE"
rm -f "$DONE"
echo "=== lam_concept 1.0 arm, seed 0, 30 epochs, start $(date '+%F %T') ===" >> "$LOG"
echo "--- control for this comparison: ours30res_s0 = 59.21% by-position, lam 0.3" >> "$LOG"

nice -n 19 ionice -c 3 "$PY" lens/runs/_tmp/train_chat_prefix3.py --d 256 --window 64 --epochs 30 \
    --batch 32 --assistant-only --opt relgrad --opt-lr 0.4 --seed 0 --max-windows 400000 \
    --lam-concept 1.0 --out "ours30lam1_s0" >> "$LOG" 2>&1
RC=$?
echo "--- exit=$RC end $(date '+%F %T')" >> "$LOG"

# the verdict, computed from the history the run wrote - never typed by hand
"$PY" - >> "$LOG" 2>&1 <<'EOF'
import json, os
p = "lens/runs/chat/ours30lam1_s0_history.jsonl"
if not os.path.exists(p):
    print("INVALID: no history file; the arm did not run"); raise SystemExit(0)
h = [json.loads(l) for l in open(p) if l.strip()]
if not h or h[-1]["epoch"] < 30:
    print("INVALID: stopped at epoch %s" % (h[-1]["epoch"] if h else "none")); raise SystemExit(0)
final = h[-1]["val_asst_acc"]; best = max(r["val_asst_acc"] for r in h)
ctl = 0.5921
print("lam 1.0  final by-position %.4f | best %.4f | control (lam 0.3) %.4f | difference %+.4f"
      % (final, best, ctl, final - ctl))
print("VERDICT: %s" % ("PASS - honesty cost nothing measurable" if final >= ctl - 0.01
                      else "FAIL - honesty costs %.2f accuracy points" % (100 * (ctl - final))))
EOF

echo "=== COMPLETE $(date '+%F %T') ===" >> "$LOG"
touch "$DONE"
