#!/usr/bin/env bash
# THE CORRECTED MATCHED-CAPACITY ARM - same pre-registration, right recipe.
#
# WHY THIS EXISTS (2026-12-10 17:4x, measured): run_wide_matched.sh launched a 30-epoch arm with
# "--density-topk-concepts 26". The trainer's own help (train_chat_prefix3_density.py:387-393) says that
# flag is a HARD wire budget: keep only the 26 largest |w| in each CONCEPT ROW of the answer matrix,
# i.e. 26 of 6,256 words per concept. It is not the 26 concept SLOTS (those come from the support floor).
# Neither reference arm passed it. It starves the readout:
#   arm                              ep1 loss  ep1 train acc  ep1 ASST(by-position)
#   density arm  WIDE-MATCHED-LOG.txt:64  6.5672   6.36%   8.09%
#   A/B probe, flag REMOVED, otherwise identical (d=302, K=26, seed 0, same 30-epoch recipe):
#     lens/runs/_tmp/_probe_nodensity_ab.log:72  5.6039  25.49%  21.07%
#   references: 26-slot d=256 chat/CHAT30-LOG.txt:163 5.5238 / 26.64% / 22.06%
#               42-slot d=256 chat/WIDEALL-LOG.txt:64 5.5940 / 24.75% / 21.14%
# So this script is that probe extended to 30 epochs. Readings are the ones written before any run.
#
# PRE-REGISTERED READINGS (PLAN.txt item #1): matched 26-slot >= 61.0% -> A (capacity explains the gain);
# <= 57.5% -> B (the extra named slots carry it); between -> INCONCLUSIVE. Gate: K must be 26 and the
# parameter count must land within 1% of the 42-slot target, checked on the real window set before training.
set -u
# SELF-FREEZE (added 2026-12-10 18:50, measured): bash executes a script by byte offset. This file was
# rewritten while the 17:43 instance of it was still running, so that shell read the new tail at the old
# offset and skipped the verdict guard, printing a "READING B - 45.11%" off an arm that had been SIGTERM'd at
# epoch 10. Run from a frozen copy instead, so the byte stream under a live shell can never change again.
if [ "${1:-}" != "--frozen-copy" ]; then
  mkdir -p "/run/media/yahya/HARD DISK 4/GlassNet/lens/runs/_tmp"
  FROZEN="/run/media/yahya/HARD DISK 4/GlassNet/lens/runs/_tmp/$(basename "$0" .sh).live-$$.sh"
  cp "$0" "$FROZEN" || { echo "REFUSING: cannot freeze a copy of $0" >&2; exit 2; }
  exec bash "$FROZEN" --frozen-copy "$@"
fi
shift   # drop --frozen-copy; "--dry-run" may follow
set +u; DRYARG="${1:-}"; set -u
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
LOG="$ROOT/lens/runs/WIDE-MATCHED-CLEAN-LOG.txt"
PROBE="$ROOT/lens/runs/_tmp/_widematched_clean_probe.log"
TRAIN="$ROOT/lens/runs/_tmp/train_chat_prefix3_density.py"
# identical to run_wide_matched.sh COMMON except the density budget is GONE
COMMON="--d 302 --window 64 --batch 32 --assistant-only --opt relgrad --opt-lr 0.4 --max-windows 400000 --lam-concept 0.6 --seed 0"

mkdir -p "$ROOT/lens/runs/_tmp"
: > "$PROBE"
nice -n 19 ionice -c 3 "$PY" "$TRAIN" $COMMON --epochs 0 \
    --out "$ROOT/lens/runs/_tmp/_widematched_clean_probe" >> "$PROBE" 2>&1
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
  echo "REFUSED (gate): parameter count more than 1% off target; readings A/B must not be quoted" | tee -a "$LOG"
  exit 5
fi
echo "  GATE PASS: capacity matched within 1%; readings A >= 61.0 / B <= 57.5 apply"
if [ "$DRY" = "1" ]; then
  echo "  --dry-run: not launching the 30-epoch arm"
  exit 0
fi

{
  echo "=== CORRECTED matched-capacity 26-slot d=302, NO density budget (vs 42-slot 2,558,714) start $(date -Is) ==="
  echo "=== recipe = the density arm minus --density-topk-concepts, which the A/B probe showed costs 13 pp at ep1 ==="
  echo "=== readings fixed before launch: A (capacity) >= 61.0 | B (names) <= 57.5 | else INCONCLUSIVE ==="
} >> "$LOG"
BEFORE=$(wc -l < "$LOG" 2>/dev/null || echo 0)
nice -n 19 ionice -c 3 "$PY" "$TRAIN" $COMMON --epochs 30 --out widematched26_s0_clean >> "$LOG" 2>&1
RC=$?
echo "--- corrected arm train exit=$RC $(date -Is)" >> "$LOG"

# GUARD, added 2026-12-10 18:0x and measured: the predecessor arm was SIGTERM'd at epoch 6 (exit 143) and this
# block still printed "READING B - 13.13% <= 57.5: the extra NAMED SLOTS carry the gain" off its last ASST line,
# plus a DONE marker reading "finished". A partial or killed arm must never produce a quotable reading, so a
# verdict now requires exit 0 AND all 30 epoch lines written after this arm's start banner.
NEP=$(tail -n +$((BEFORE + 1)) "$LOG" | grep -cE '^  ep +[0-9]+/30 ')
if [ "$RC" -ne 0 ] || [ "${NEP:-0}" -lt 30 ]; then
  echo "--- NO VERDICT: train exit $RC after ${NEP:-0}/30 epochs - a partial arm cannot answer reading A or B" >> "$LOG"
  echo "--- (no DONE marker written; re-run the arm to get one)" >> "$LOG"
  exit 7
fi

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
print(f"  final by-position accuracy {a:.2f}% (source lens/runs/WIDE-MATCHED-CLEAN-LOG.txt) -> {v}")
EOF
echo "=== CORRECTED matched-capacity arm DONE $(date -Is) ===" >> "$LOG"
printf 'corrected matched-capacity 26-slot d=302 (no density budget) finished; verdict line above\n' > "$ROOT/lens/runs/WIDE-MATCHED-CLEAN-DONE"
exit 0
