#!/usr/bin/env bash
# RESUME the corrected matched-capacity arm from its epoch-8 checkpoint (lens/runs/ide work 2026-12-10 18:3x).
#
# WHY THIS EXISTS (measured): run_wide_matched_clean.sh was started from an agent tool cell with plain
# backgrounding. The training process (pid 2831) reached epoch 8 of 30 - log lines in
# lens/runs/WIDE-MATCHED-CLEAN-LOG.txt show ep 8/30 ASST(by-position) 43.15% at 18:28 - then the whole
# bash wrapper disappeared without the "--- corrected arm train exit=" line the script writes on any
# clean exit. Same class as the predecessor density arm (exit 143 = SIGTERM at ep 6): a job launched from
# a tool cell dies with that cell. The fix is not a retry, it is a different launch: setsid, its own
# session, no controlling terminal, so the arm outlives the turn that started it.
#
# It resumes rather than restarts, because the trainer checkpoints every epoch plus the RNG sidecar
# (lens/runs/chat/widematched26_s0_clean_ep8.npz and ..._ep8_rng.json, 10,255,372 bytes), and its own
# --resume/--resume-ep path rebuilds the exact RNG state so epochs 9..30 continue the same trajectory
# instead of re-drawing a different one. Recipe is unchanged: same COMMON flags, no density budget.
#
# VERDICT GUARD (kept from the parent script, tightened for a resume): a quotable reading requires
# exit 0 AND an "ep 30/30" line. 22 epochs are logged here, not 30, so counting to 30 would be wrong.
set -u
ROOT="/run/media/yahya/HARD DISK 4/GlassNet"
cd "$ROOT" || exit 2
unset PYTHONPATH PYTHONHOME TC_CONCEPTS
export PYTHONPATH="$ROOT:$ROOT/lens/scripts:$ROOT/lens/runs/_tmp"
export TC_CONCEPTS=chat_concepts_wide
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3
export CHAT_DATA_DIR="$ROOT/data/chat/prepared_bpe"
PY="$ROOT/.venv-gpu/bin/python3"; [ -x "$PY" ] || PY=python3

LOG="$ROOT/lens/runs/WIDE-MATCHED-CLEAN-LOG.txt"
TRAIN="$ROOT/lens/runs/_tmp/train_chat_prefix3_density.py"
CKPT="$ROOT/lens/runs/chat/widematched26_s0_clean_ep8.npz"
RNG="$ROOT/lens/runs/chat/widematched26_s0_clean_ep8_rng.json"
COMMON="--d 302 --window 64 --batch 32 --assistant-only --opt relgrad --opt-lr 0.4 --max-windows 400000 --lam-concept 0.6 --seed 0"

[ -f "$CKPT" ] || { echo "REFUSING: no checkpoint $CKPT" | tee -a "$LOG"; exit 4; }
[ -f "$RNG" ]  || { echo "REFUSING: no RNG sidecar $RNG (resume would not be the same trajectory)" | tee -a "$LOG"; exit 4; }
[ -f "$TRAIN" ] || { echo "REFUSING: no trainer $TRAIN" | tee -a "$LOG"; exit 4; }

{
  echo "=== RESUME corrected matched-capacity 26-slot d=302 from ep8 $(date -Is) ==="
  echo "=== checkpoint $CKPT ($(stat -c %s "$CKPT") bytes) + $RNG -> epochs 9..30, recipe identical ==="
  echo "=== readings unchanged and fixed before the first launch: A >= 61.0 | B <= 57.5 | else INCONCLUSIVE ==="
} >> "$LOG"

nice -n 19 ionice -c 3 "$PY" "$TRAIN" $COMMON --epochs 30 \
    --resume "$CKPT" --resume-ep 8 --out widematched26_s0_clean >> "$LOG" 2>&1
RC=$?
echo "--- resume train exit=$RC $(date -Is)" >> "$LOG"

LAST=$(grep -cE '^  ep +30/30 ' "$LOG")
RESUMED=$(tail -n 400 "$LOG" | grep -cE '^  ep +(9|1[0-9]|2[0-9]|30)/30 ')
if [ "$RC" -ne 0 ] || [ "${LAST:-0}" -lt 1 ] || [ "${RESUMED:-0}" -lt 22 ]; then
  echo "--- NO VERDICT: resume exit $RC, ep30 line=$LAST, resumed epoch lines=$RESUMED/22 - a partial arm cannot answer A or B" >> "$LOG"
  exit 7
fi

FINAL=$(grep -o 'ASST(by-position) ppl [0-9.]* acc [0-9.]*%' "$LOG" | tail -1 | grep -o 'acc [0-9.]*%' | tr -dc '0-9.')
python3 - "$FINAL" <<'EOF' >> "$LOG"
import sys
a = float(sys.argv[1])
if a >= 61.0:   v = f"READING A - {a:.2f}% >= 61.0: CAPACITY explains the 42-vs-26 gain"
elif a <= 57.5: v = f"READING B - {a:.2f}% <= 57.5: the extra NAMED SLOTS carry the gain"
else:           v = f"INCONCLUSIVE - {a:.2f}% sits between 57.5 and 61.0: no verdict"
print(f"  final by-position accuracy {a:.2f}% (source lens/runs/WIDE-MATCHED-CLEAN-LOG.txt) -> {v}")
EOF
echo "=== RESUME arm DONE $(date -Is) ===" >> "$LOG"
printf 'resumed corrected matched-capacity arm finished ep30; verdict line in WIDE-MATCHED-CLEAN-LOG.txt\n' > "$ROOT/lens/runs/WIDE-MATCHED-CLEAN-DONE"
exit 0
