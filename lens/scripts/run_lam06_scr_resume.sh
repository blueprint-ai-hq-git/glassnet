#!/usr/bin/env bash
# RESUME the scrambled-label control after the overnight stop, then run seeds 1 and 2 fresh.
#
# WHY THIS ARM. lam_concept 0.6 costs 3.46 points for full concept honesty on three seeds (55.56 +-0.27 vs a 59.02
# control, all 26 concepts honest). This arm keeps loss term, weight, flags, data and seeds identical and destroys
# only the MEANING of the 26 concept targets, so the two arms pair seed for seed and the 3.46 can be split into
# "the real meanings cost this" versus "carrying any extra pressure costs this".
#
# PRE-REGISTERED INTERPRETATION, written before any result (means over three seeds, seed-paired):
#   A  scrambled - real >= +1.0 points  -> matching REAL concepts is what costs; better concept definitions are the lever.
#   B  |scrambled - real| < 1.0 points  -> the cost is the extra loss term itself, whatever it is asked to match.
#   C  real - scrambled >= +1.0 points  -> label honesty itself buys accuracy; the 3.46 buys something.
#   A seed that never reaches epoch 30 has no verdict and is reported as such.
set -uo pipefail
ROOT="${GLASSNET_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$ROOT" || exit 2
unset PYTHONPATH PYTHONHOME
export PYTHONPATH="$ROOT:$ROOT/lens/scripts:$ROOT/lens/runs/_tmp"
PY="$ROOT/.venv-gpu/bin/python3"; [ -x "$PY" ] || PY=python3
"$PY" -c "import numpy" 2>/dev/null || { echo "REFUSING: no numpy in $PY" >&2; exit 3; }
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export CHAT_DATA_DIR="$ROOT/data/chat/prepared_bpe"
export TC_CONCEPTS=chat_concepts_scrambled
LOG="$ROOT/lens/runs/chat/LAM06-SCR-LOG.txt"
DONE="$ROOT/lens/runs/chat/LAM06-SCR-DONE"
rm -f "$DONE"
"$PY" -m py_compile "$ROOT/lens/scripts/chat_concepts_scrambled.py" || { echo "REFUSING: scrambled module does not compile" >&2; exit 5; }
echo "=== scrambled control RESUMED $(date '+%F %T') : seed 0 from epoch 12, then seeds 1-2 fresh ===" >> "$LOG"

echo "--- seed 0 resume start $(date '+%F %T')" >> "$LOG"
nice -n 19 ionice -c 3 "$PY" lens/runs/_tmp/train_chat_prefix3.py --d 256 --window 64 --epochs 30 \
    --batch 32 --assistant-only --opt relgrad --opt-lr 0.4 --seed 0 --max-windows 400000 \
    --lam-concept 0.6 --resume "/run/media/yahya/HARD DISK 4/GlassNet/lens/runs/chat/ours30scr_s0_ep12.npz" --resume-ep 12 --out "ours30scr_s0" >> "$LOG" 2>&1 &
TPID=$!
ok=0
for i in $(seq 1 150); do
    if grep -q "concept module: chat_concepts_scrambled" "$LOG" 2>/dev/null; then ok=1; break; fi
    if ! kill -0 "$TPID" 2>/dev/null; then break; fi
    sleep 1
done
if [ "$ok" != "1" ]; then echo "--- seed 0 REFUSED: trainer did not report the scrambled module" >> "$LOG"; kill "$TPID" 2>/dev/null; echo REFUSED > "$DONE"; exit 6; fi
wait "$TPID"; echo "--- seed 0 resume train exit=$? $(date '+%F %T')" >> "$LOG"

for S in 1 2; do
    echo "--- seed $S start $(date '+%F %T')" >> "$LOG"
    nice -n 19 ionice -c 3 "$PY" lens/runs/_tmp/train_chat_prefix3.py --d 256 --window 64 --epochs 30 \
        --batch 32 --assistant-only --opt relgrad --opt-lr 0.4 --seed "$S" --max-windows 400000 \
        --lam-concept 0.6 --out "ours30scr_s${S}" >> "$LOG" 2>&1 &
    TPID=$!
    wait "$TPID"; echo "--- seed $S train exit=$? $(date '+%F %T')" >> "$LOG"
done

"$PY" - <<'EOF' >> "$LOG" 2>&1
import json, glob, os, statistics as st_
P = os.environ.get("GLASSNET_ROOT") or os.getcwd()
rows = {}
for f in sorted(glob.glob(P + "/lens/runs/chat/ours30scr_s*_history.jsonl")):
    h = [json.loads(l) for l in open(f) if l.strip()]
    if h:
        rows[os.path.basename(f)] = (h[-1]["epoch"], h[-1]["val_asst_acc"])
for k, (e, v) in sorted(rows.items()):
    print("  %-34s epoch %2d  %.4f  %s" % (k, e, v, "FULL" if e == 30 else "partial - no verdict"))
full = [v for e, v in rows.values() if e == 30]
real = [0.5549, 0.5533, 0.5586]
if len(full) == 3:
    m = st_.mean(full); r = st_.mean(real); d = (m - r) * 100
    print("SCRAMBLED mean %.4f  REAL mean %.4f  difference %+.2f points" % (m, r, d))
    print("VERDICT: " + ("A: matching real concepts is what costs" if d >= 1.0 else
                         "C: label honesty itself buys accuracy" if d <= -1.0 else
                         "B: the cost is the extra loss term, whatever it is asked to match"))
else:
    print("NO VERDICT: only %d of 3 seeds reached epoch 30" % len(full))
EOF
echo "=== COMPLETE $(date '+%F %T') ===" >> "$LOG"
echo COMPLETE > "$DONE"
