#!/usr/bin/env bash
# WHERE DOES THE 3.46 POINTS GO? Scrambled-label control for lam_concept 0.6, seeds 0-2, 30 epochs.
#
# WHY. lam 0.6 at 3 seeds: 55.49 / 55.33 / 55.86, mean 55.56 +-0.27, all 26 concepts honest, against a
# control at 59.02 +-0.57 = a cost of 3.46 points. That says the price exists, not what it is made of.
# This arm changes exactly ONE thing: the token sets behind the 26 concept slots are permuted among the
# slots (chat_concepts_scrambled, seeded 20261205). Loss term, weight, architecture, data, flags and
# seeds are identical to ours30lam06_s{0,1,2}, so the two arms pair seed for seed.
#
# PRE-REGISTERED INTERPRETATION, written before any result exists (means of three seeds):
#   A  scrambled - real >= +1.0 points   -> matching REAL concepts is what costs; better concept
#                                           definitions are the lever, not the loss term.
#   B  |scrambled - real| < 1.0 points   -> the cost is the extra loss term itself, whatever it is
#                                           asked to match; the lever is the term, not the concepts.
#   C  real - scrambled >= +1.0 points   -> label honesty itself buys accuracy, and the 3.46 is a
#                                           price paid for something that also helps.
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
echo "=== scrambled-label control for lam 0.6, seeds 0-2, start $(date '+%F %T') ===" >> "$LOG"
echo "--- real-concept reference: 55.49 / 55.33 / 55.86, mean 55.56 +-0.27 (3 seeds, all 26 concepts honest)" >> "$LOG"
echo "--- control lam 0.3: 59.02 +-0.57. ONE knob changed: concept token sets permuted among the 26 slots." >> "$LOG"

for S in 0 1 2; do
    echo "--- seed $S start $(date '+%F %T')" >> "$LOG"
    nice -n 19 ionice -c 3 "$PY" lens/runs/_tmp/train_chat_prefix3.py --d 256 --window 64 --epochs 30 \
        --batch 32 --assistant-only --opt relgrad --opt-lr 0.4 --seed "$S" --max-windows 400000 \
        --lam-concept 0.6 --out "ours30scr_s${S}" >> "$LOG" 2>&1 &
    TPID=$!
    # SILENT-NO-OP GUARD: the trainer logs which concept module it used. If that line never appears, or
    # names anything else, stop immediately instead of burning 45 minutes on the wrong arm.
    ok=0
    for i in $(seq 1 120); do
        if grep -q "concept module: chat_concepts_scrambled" "$LOG" 2>/dev/null; then ok=1; break; fi
        if ! kill -0 "$TPID" 2>/dev/null; then break; fi
        sleep 1
    done
    if [ "$ok" != "1" ]; then
        echo "--- seed $S REFUSED: trainer did not report the scrambled concept module, stopping" >> "$LOG"
        kill "$TPID" 2>/dev/null; wait "$TPID" 2>/dev/null
        echo "REFUSED" >> "$DONE"; exit 6
    fi
    echo "--- seed $S confirmed using chat_concepts_scrambled" >> "$LOG"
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
    verdict = ("A: matching real concepts is what costs" if d >= 1.0 else
               "C: label honesty itself buys accuracy" if d <= -1.0 else
               "B: the cost is the loss term, whatever it is asked to match")
    print("VERDICT: " + verdict)
else:
    print("NO VERDICT: only %d of 3 seeds reached epoch 30" % len(full))
EOF
echo "=== COMPLETE $(date '+%F %T') ===" >> "$LOG"
echo "COMPLETE" > "$DONE"
