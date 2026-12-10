#!/usr/bin/env bash
# MATCHED-CAPACITY control for the 42-vs-26 slot gain - the launcher PLAN.txt item #1 promised.
# WHY: the 42-slot arm beat the 26-slot arm by +7.86 pp (63.81/63.09/63.36 vs 55.49/55.33/55.86,
# PLANS.md 331.1), but widening the passage DID TWO THINGS AT ONCE: it added capacity (d=256, K=42 ->
# 2,558,714 params vs 2,196,458 for K=26) and it moved per-unit concept pressure. This arm holds the
# SLOT COUNT at 26 and pays the capacity back by widening d 256 -> 302, so the two arms carry the same
# parameters and differ in how many named slots they expose.
# PRE-REGISTERED READINGS (PLAN.txt item #1, written before any run):
#   READING A (capacity explains the gain): matched 26-slot >= 61.0%
#   READING B (the extra named slots carry it): matched 26-slot <= 57.5%
#   else INCONCLUSIVE between. A verdict is refused unless the achieved parameter count lands within
#   1% of the 42-slot target - the gate is enforced below, before the arm is allowed to start.
# CORRECTION 2026-12-10 17:2x, measured: the first dry-run REFUSED at 2,842,213 params (+11.08%) and the
# reason was NOT d. Two separate faults, both fixed here:
#   (1) TC_CONCEPTS was chat_concepts_wide_all (K=42, the 42-slot arm) - so the "26-slot" arm would have
#       been a 42-slot arm at d=302, no capacity match at all. The 26-slot arm is chat_concepts_wide
#       (2,196,458 params at d=256, lens/runs/chat/CHAT30-LOG.txt:165).
#   (2) the probe trained 1 epoch on --max-windows 640, and the concept support floor is computed over the
#       training windows, so the probe built K=37 instead of the arm's K. A cheap probe now runs
#       --epochs 0 on the REAL window set: it builds the net and prints params without training (~22 s),
#       and the gate also asserts K=26 so a filtered concept set cannot slip through.
set -u
ROOT="/run/media/yahya/HARD DISK 4/GlassNet"
cd "$ROOT" || exit 2
unset PYTHONPATH PYTHONHOME TC_CONCEPTS
export PYTHONPATH="$ROOT:$ROOT/lens/scripts:$ROOT/lens/runs/_tmp"
export TC_CONCEPTS=chat_concepts_wide
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3
export CHAT_DATA_DIR="$ROOT/data/chat/prepared_bpe"
PY="$ROOT/.venv-gpu/bin/python3"; [ -x "$PY" ] || PY=python3
"$PY" -c "import numpy" 2>/dev/null || { echo "REFUSING: no numpy in $PY" >&2; exit 3; }

TARGET=2558714          # 42-slot arm at d=256, measured: chat/DENSITY-CONCEPTS200-S1-SEED1-LOG.txt:58
DRY=0; [ "${1:-}" = "--dry-run" ] && DRY=1
LOG="$ROOT/lens/runs/WIDE-MATCHED-LOG.txt"
PROBE="$ROOT/lens/runs/_tmp/_widematched_probe.log"
TRAIN="$ROOT/lens/runs/_tmp/train_chat_prefix3_density.py"
COMMON="--d 302 --window 64 --batch 32 --assistant-only --opt relgrad --opt-lr 0.4 --max-windows 400000 --lam-concept 0.6 --seed 0 --density-topk-concepts 26"

# --- GATE 1: can this machine's trainer build the 26-slot arm at d=302, at the right size? ---------
# --epochs 0 builds the net on the arm's REAL window set and stops before training (~22 s measured), so
# the parameter count and K are the ones the 30-epoch arm would carry. Training a truncated probe would
# re-derive the concept support floor from 640 windows and report a different K (measured: 37 vs 42).
mkdir -p "$ROOT/lens/runs/_tmp"
: > "$PROBE"
nice -n 19 ionice -c 3 "$PY" "$TRAIN" $COMMON --epochs 0 \
    --out "$ROOT/lens/runs/_tmp/_widematched_probe" >> "$PROBE" 2>&1
PROBE_RC=$?
GOT=$(grep -o 'model: [0-9,]* params' "$PROBE" | head -1 | tr -dc '0-9')
GOTK=$(grep -o 'K=[0-9]*' "$PROBE" | head -1 | tr -dc '0-9')
if [ -z "${GOT:-}" ]; then
  echo "REFUSING: probe printed no parameter count (exit $PROBE_RC) - see $PROBE" | tee -a "$LOG"
  exit 4
fi
if [ "${GOTK:-0}" != "26" ]; then
  echo "REFUSING: probe built K=${GOTK:-?} concepts, not the 26 the control must hold - see $PROBE" | tee -a "$LOG"
  exit 4
fi
python3 - "$GOT" "$TARGET" <<'EOF'
import sys
got, tgt = int(sys.argv[1]), int(sys.argv[2])
drift = (got - tgt) / tgt * 100.0
print(f"  matched arm: {got:,} params vs 42-slot target {tgt:,} -> drift {drift:+.2f}%")
sys.exit(0 if abs(drift) <= 1.0 else 5)
EOF
GATE_RC=$?
if [ "$GATE_RC" -ne 0 ]; then
  echo "REFUSED (gate): matched 26-slot parameter count is more than 1% off the 42-slot target, so the arm would not answer the capacity question" | tee -a "$LOG"
  echo "  adjust --d and re-run; the reading (A >= 61.0, B <= 57.5) must not be quoted from this arm" | tee -a "$LOG"
  exit 5
fi
echo "  GATE PASS: capacity matched within 1%; pre-registered readings A >= 61.0 / B <= 57.5 apply"
if [ "$DRY" = "1" ]; then
  echo "  --dry-run: not launching the 30-epoch arm"
  exit 0
fi

# --- the real arm: 30 epochs, seed 0, one core, nice 19 ------------------------------------------
{
  echo "=== matched-capacity 26-slot d=302 (vs 42-slot 2,558,714) start $(date -Is) ==="
  echo "=== readings fixed before launch: A (capacity) >= 61.0 | B (names) <= 57.5 | else INCONCLUSIVE ==="
} >> "$LOG"
BEFORE=$(wc -l < "$LOG" 2>/dev/null || echo 0)
nice -n 19 ionice -c 3 "$PY" "$TRAIN" $COMMON --epochs 30 --out widematched26_s0 >> "$LOG" 2>&1
RC=$?
echo "--- matched 26-slot d=302 train exit=$RC $(date -Is)" >> "$LOG"

# GUARD, added 2026-12-10 18:0x and measured: this arm was SIGTERM'd at epoch 6 (exit 143) and the block below
# still printed "READING B - 13.13% <= 57.5" off its last ASST line and wrote a DONE marker reading "finished".
# A partial arm must never produce a quotable reading: a verdict requires exit 0 AND 30 epoch lines after the banner.
NEP=$(tail -n +$((BEFORE + 1)) "$LOG" | grep -cE '^  ep +[0-9]+/30 ')
if [ "$RC" -ne 0 ] || [ "${NEP:-0}" -lt 30 ]; then
  echo "--- NO VERDICT: train exit $RC after ${NEP:-0}/30 epochs - a partial arm cannot answer reading A or B" >> "$LOG"
  echo "--- (no DONE marker written; re-run the arm to get one)" >> "$LOG"
  exit 7
fi

# --- final reading, read off the log rather than remembered ------------------------------------
FINAL=$(grep -o 'ASST(by-position) ppl [0-9.]* acc [0-9.]*%' "$LOG" | tail -1 | grep -o 'acc [0-9.]*%' | tr -dc '0-9.')
if [ -z "${FINAL:-}" ]; then
  echo "--- NO VERDICT: no ASST(by-position) line in $LOG (train exit $RC)" >> "$LOG"
  exit 6
fi
python3 - "$FINAL" <<'EOF' >> "$LOG"
import sys
a = float(sys.argv[1])
if a >= 61.0:   v = f"READING A - {a:.2f}% >= 61.0: CAPACITY explains the 42-vs-26 gain"
elif a <= 57.5: v = f"READING B - {a:.2f}% <= 57.5: the extra NAMED SLOTS carry the gain"
else:           v = f"INCONCLUSIVE - {a:.2f}% sits between 57.5 and 61.0: no verdict"
print(f"  final by-position accuracy {a:.2f}% (source lens/runs/WIDE-MATCHED-LOG.txt) -> {v}")
EOF
echo "=== matched-capacity arm DONE $(date -Is) -> lens/runs/WIDE-MATCHED-DONE" >> "$LOG"
printf 'matched-capacity 26-slot d=302 finished; verdict line above\n' > "$ROOT/lens/runs/WIDE-MATCHED-DONE"
exit 0
