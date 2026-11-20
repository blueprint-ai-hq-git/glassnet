#!/bin/bash
# THE AGE KEY, END TO END, AT THE QUALIFYING BUDGET - the test that matters for the product.
#
# Probe result: on delayed recall the age key took delay-8 accuracy from 20.61% to 85.61% (+65.01), replicated at three seeds with per-seed deltas +62.1 to
# +69.5. That proves the key fixes ADDRESSING on a synthetic task. It says nothing about next-token prediction on real text, which is what this arm tests.
#
# DESIGN: ONE new arm, not two. `win6kon` (window bank K=8, tied readout, 6000 steps, seed 0, no age key) is already running as part of the win6k pair, so
# the age-key arm is paired against it on seed, data order, parameter count (bar K*H = 2048) and budget. Nothing else differs. age_emb starts at ZERO, which
# is a verified bit-exact no-op, so the two arms begin identical and diverge only if training moves the key.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN:
#   P1 both arms beat the matched constant (13.14% <unk>-excluded) - if not, the budget is still too low to judge anything and I say so
#   P2 the age-key arm beats win6kon by >= 0.5 points on the TRAINER line
#   P3 the age-key arm beats win6kon on the INDEPENDENT evaluator too (same sign on both instruments) - a delta on one instrument is not a delta
#   P4 the key actually trains: ||age_emb|| after training is non-zero and reported
# FALSIFIER: no gain on BOTH instruments -> the key fixes synthetic recall but does nothing for real text, meaning real text does not demand positional
#   recall at this budget. Recorded, and the next item is FLAW 4 (the 5.34% <unk> positions), not more memory architecture.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
STEPS=${STEPS:-6000}
CK_PREFIX=${CK_PREFIX:-win6kage2}   # a SHELL variable, not just an env assignment: the derived paths below depend on it
K=${K:-8}
STEPS_EP=${STEPS}
# DEFINED BEFORE FIRST USE (the probe below reads AGE_CK): an earlier version defined these after the probe, so the probe resolved an empty path
AGE_CK="lens/runs/chat/${CK_PREFIX}_K${K}_ep${STEPS_EP}.npz"
CTRL_CK="lens/runs/chat/win6kon_K8_ep${STEPS_EP}.npz"
echo "=== AGE KEY end-to-end, K=8, $STEPS steps, $(date '+%F %T') ===" | tee lens/runs/AGEKEY-E2E.txt
# RESUME FROM THE FURTHEST CHECKPOINT (added 2026-11-19 18:15). The arm was stopped at step 5025 when the machine was force-shut down. Restarting
# from step 0 would throw away 5000 steps; the trainer now has a real resume path (absolute lr schedule, refuses on any missing tensor), so if a
# checkpoint exists we continue it. RESUME_CHECK=1 was run first and printed "RESUME CHECK OK: every tensor matched, schedule anchored".
RESUME_FROM=""
for c in $(ls -1t lens/runs/chat/${CK_PREFIX}_K${K:-8}_ep*.npz 2>/dev/null); do
  ep=$(echo "$c" | grep -oE '_ep[0-9]+\.npz$' | grep -oE '[0-9]+')
  if [ -n "$ep" ] && [ "$ep" -lt "$STEPS" ]; then RESUME_FROM="$c"; break; fi
done
if [ -n "$RESUME_FROM" ]; then
  echo "resuming from $RESUME_FROM (continuing to step $STEPS)" | tee -a lens/runs/AGEKEY-E2E.txt
  RESUME_ARG="RESUME=$RESUME_FROM"
else
  echo "no usable checkpoint - training $STEPS steps from scratch" | tee -a lens/runs/AGEKEY-E2E.txt
  RESUME_ARG="RESUME="
fi
env -u PYTHONPATH -u PYTHONHOME BANK_IMPL=window AGE_KEY=1 K=8 TIE=1 STEPS="$STEPS" BATCH=16 SEED=0 "$RESUME_ARG" \
  CK_PREFIX="$CK_PREFIX" AGE_INIT=0.40 LOG=lens/runs/AGEKEY2-E2E-arm.txt EVAL_CHUNKS=104 taskset -c 6,7 nice -n 19 ionice -c3 \
  .venv-gpu/bin/python3 -u lens/scripts/train_tokmem_chat.py >> lens/runs/chain_agekey_e2e.out 2>&1
echo "--- trainer line, age key vs its paired control ---" | tee -a lens/runs/AGEKEY-E2E.txt
printf 'win6kon (no key): '; grep -E 'HELD-OUT' lens/runs/WIN6K-on.txt 2>/dev/null | tail -1 | tee -a lens/runs/AGEKEY-E2E.txt
printf 'win6kage (key):   '; grep -E 'HELD-OUT' lens/runs/AGEKEY-E2E-arm.txt 2>/dev/null | tail -1 | tee -a lens/runs/AGEKEY-E2E.txt
grep -E 'HELD-OUT vs CONSTANT' lens/runs/AGEKEY-E2E-arm.txt 2>/dev/null | tail -1 | tee -a lens/runs/AGEKEY-E2E.txt
echo "--- did the key train? ---" | tee -a lens/runs/AGEKEY-E2E.txt
env -u PYTHONPATH -u PYTHONHOME .venv-gpu/bin/python3 -c "
import numpy as np
z=np.load('${AGE_CK}', allow_pickle=False)
a=z['bank_age_emb'] if 'bank_age_emb' in z.files else None
print('  age_emb present:', a is not None, '| ||age_emb|| =', float(np.abs(a).sum()) if a is not None else None)
" 2>&1 | tee -a lens/runs/AGEKEY-E2E.txt
echo "--- INDEPENDENT evaluator, both arms, same draw (P3) ---" | tee -a lens/runs/AGEKEY-E2E.txt
# FALSE-COMPLETION FIX (2026-11-19 20:30): the previous version hardcoded the OLD prefix 'win6kage' here while the arm trained as 'win6kage2', so this
# command failed with FileNotFoundError and the script still printed COMPLETE. Now the checkpoint name is derived from CK_PREFIX, the evaluator must be
# given two files that EXIST, and COMPLETE is only printed if the evaluator actually produced its two lines.
FAIL=0
for f in "$AGE_CK" "$CTRL_CK"; do
  if [ ! -f "$f" ]; then echo "EVAL SKIPPED: missing $f" | tee -a lens/runs/AGEKEY-E2E.txt; FAIL=1; fi
done
if [ "$FAIL" -eq 0 ]; then
  env -u PYTHONPATH -u PYTHONHOME DRAW_SEED=4242 EVAL_CHUNKS=104 nice -n 19 ionice -c3 taskset -c 6,7 \
    .venv-gpu/bin/python3 -u tools/eval_any.py "$CTRL_CK" "$AGE_CK" > lens/runs/AGEKEY-E2E-eval.txt 2>&1
  RC=$?
  grep -E 'npz|SAME-DRAW' lens/runs/AGEKEY-E2E-eval.txt | tee -a lens/runs/AGEKEY-E2E.txt
  LINES=$(grep -c 'SAME-DRAW' lens/runs/AGEKEY-E2E-eval.txt || true)
  if [ "$RC" -ne 0 ] || [ "$LINES" -ne 2 ]; then
    echo "AGEKEY-E2E FAILED: evaluator rc=$RC, SAME-DRAW lines=$LINES (expected 2) - NOT complete" | tee -a lens/runs/AGEKEY-E2E.txt
    FAIL=1
  fi
fi
if [ "$FAIL" -eq 0 ]; then
  echo "AGEKEY-E2E COMPLETE" | tee -a lens/runs/AGEKEY-E2E.txt
else
  echo "AGEKEY-E2E INCOMPLETE - see the lines above" | tee -a lens/runs/AGEKEY-E2E.txt
  exit 1
fi
