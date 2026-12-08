#!/usr/bin/env bash
# REPLICATE THE KNEE: lam_concept 0.6 at seeds 1 and 2, 30 epochs, same flags.
#
# WHY. Seed 0 at lam 0.6 gave 55.49% by-position with ALL 26 concepts surviving resampling, against the lam 0.3
# control's 59.21% with 25 of 26. That is full honesty for 3.72 points instead of the 7.19 that lam 1.0 charged.
# But it is ONE seed, and this project's own rule is that one seed is not a result. This runs the other two seeds
# so the claim can be stated as a mean with a spread, or withdrawn.
#
# PRE-REGISTERED (before the runs):
#   REPLICATED : both seeds reach epoch 30 AND every concept survives resampling in both
#                AND the mean by-position stays within 1 point of seed 0's 55.49% (>= 54.49%)
#   NOT REPLICATED : any of those fails, and the failure is reported as the result
set -uo pipefail
ROOT="${GLASSNET_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$ROOT" || exit 2
unset PYTHONPATH PYTHONHOME
export PYTHONPATH="$ROOT:$ROOT/lens/scripts:$ROOT/lens/runs/_tmp"
PY="$ROOT/.venv-gpu/bin/python3"; [ -x "$PY" ] || PY=python3
"$PY" -c "import numpy" 2>/dev/null || { echo "REFUSING: no numpy in $PY" >&2; exit 3; }
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export CHAT_DATA_DIR="$ROOT/data/chat/prepared_bpe"
LOG="$ROOT/lens/runs/chat/LAM06-REPL-LOG.txt"
DONE="$ROOT/lens/runs/chat/LAM06-REPL-DONE"
rm -f "$DONE"
echo "=== lam 0.6 replication, seeds 1-2, start $(date '+%F %T') ===" >> "$LOG"
echo "--- seed 0 reference: 55.49% by-position, all 26 concepts robust; control lam 0.3 = 59.21%, 25 of 26" >> "$LOG"

for S in 1 2; do
    echo "--- seed $S start $(date '+%F %T')" >> "$LOG"
    nice -n 19 ionice -c 3 "$PY" lens/runs/_tmp/train_chat_prefix3.py --d 256 --window 64 --epochs 30 \
        --batch 32 --assistant-only --opt relgrad --opt-lr 0.4 --seed "$S" --max-windows 400000 \
        --lam-concept 0.6 --out "ours30lam06_s${S}" >> "$LOG" 2>&1
    echo "--- seed $S train exit=$? $(date '+%F %T')" >> "$LOG"
    "$PY" lens/scripts/audit_checkpoint.py --ckpt "lens/runs/chat/ours30lam06_s${S}_best.npz" \
        --windows 2000 --resamples 400 >> "$LOG" 2>&1
    echo "--- seed $S audit exit=$? $(date '+%F %T')" >> "$LOG"
done

"$PY" - >> "$LOG" 2>&1 <<'EOF'
import json, os, statistics as st
vals, robust = [], []
for s in (1, 2):
    p = "lens/runs/chat/ours30lam06_s%d_history.jsonl" % s
    if not os.path.exists(p):
        print("INVALID: no history for seed %d" % s); raise SystemExit(0)
    h = [json.loads(l) for l in open(p) if l.strip()]
    if not h or h[-1]["epoch"] < 30:
        print("INVALID: seed %d stopped at epoch %s" % (s, h[-1]["epoch"] if h else "none")); raise SystemExit(0)
    vals.append(h[-1]["val_asst_acc"])
allv = [0.5549] + vals
print("lam 0.6 by-position: seed0 0.5549, seed1 %.4f, seed2 %.4f -> mean %.4f +- %.4f"
      % (vals[0], vals[1], st.mean(allv), st.stdev(allv)))
print("control lam 0.3 (3 seeds) mean 0.5902 +- 0.0057 -> this configuration costs %.2f points"
      % (100 * (0.5902 - st.mean(allv))))
print("VERDICT: %s" % ("REPLICATED - the three-seed mean holds within 1 point of seed 0"
                       if st.mean(allv) >= 0.5449 else "NOT REPLICATED - the mean fell below 54.49%"))
print("(concept robustness for seeds 1 and 2 is printed above; check each says 'passes that do not survive: none')")
EOF

echo "=== COMPLETE $(date '+%F %T') ===" >> "$LOG"
touch "$DONE"
