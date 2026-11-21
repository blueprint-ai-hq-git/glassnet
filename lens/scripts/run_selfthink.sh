#!/bin/bash
# PHASE 6.1 GATE: the self-assessment head, 3 seeds, TWO ARMS (2026-11-21 11:10)
#
# THE MECHANISM: beside every prediction the model outputs a score for "is this prediction of mine right?". It reads the same
# normalised hidden state the answer is read from and its gradient goes back through the same LayerNorm (the extra_dhn hook added
# today; the certified backward pass still passes at worst relative 4.633e-07 after the patch).
#
# SMOKE (200 steps, tiny model) ALREADY SHOWED THE CRUX: head AUROC 0.9119, trivial max-softmax baseline 0.9457, margin -0.0338.
# So the head ranks well but the baseline that every model already has beats it. That is 200 steps, not convergence - this run is the
# real test. If the margin is still negative at 3000 steps, the head is decorative and must be said to be decorative.
#
# TWO ARMS PER SEED, because "thinking while training" must not cost the language task:
#   A_headoff  alpha 0.0  -> head gradient is zero, so the model is exactly the no-head model (P4 control)
#   B_headon   alpha 0.5  -> the inner loop is active
#
# PREDICTIONS, WRITTEN BEFORE THE RUN:
#   P1 head ranks its own correctness: AUROC >= 0.70 on all three seeds.
#   P2 head beats the trivial baseline by >= +0.02 on the mean of three seeds. THIS IS THE ONE THAT DECIDES.
#   P3 the score spreads rather than sitting on a constant (std >= 0.05, >=5% below 0.5 and >=5% above).
#   P4 thinking costs nothing: held-out rule accuracy with the head is within 1.0 point of without it, paired on seed.
# FALSIFIER: mean head AUROC < 0.60 -> the internal state does not carry enough information about its own correctness for any inner
#   loop to act on, and PHASE 6 CLOSES rather than being patched into looking better.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
RUN_TAG=${RUN_TAG:-$(date +%Y%m%d-%H%M)}
OUT=lens/runs/SELFTHINK-${RUN_TAG}.txt
: >> "$OUT"
echo "=== self-assessment head, 3 seeds, two arms, 3000 steps, $(date '+%F %T') ===" | tee -a "$OUT"
for S in 0 1 2; do
  for ARM in "A_headoff 0.0" "B_headon 0.5"; do
    set -- $ARM
    LBL=$1; AL=$2
    LOG="lens/runs/chain_selfthink_${LBL}_s${S}_${RUN_TAG}.out"
    echo "--- seed $S $LBL (alpha $AL) ---" | tee -a "$OUT"
    env -u PYTHONPATH -u PYTHONHOME PYTHONPATH=. nice -n 19 ionice -c3 taskset -c 6,7 \
      .venv-gpu/bin/python3 -u lens/selfthink.py --steps 3000 --batch 32 --d 64 --layers 2 --heads 4 \
      --seed "$S" --alpha "$AL" > "$LOG" 2>&1
    RC=$?
    OUTCOME=$(grep -m1 'OUTCOME:' "$LOG" | sed 's/.*OUTCOME: //')
    if [ -z "$OUTCOME" ]; then echo "  seed $S $LBL CRASHED rc=$RC" | tee -a "$OUT"; tail -4 "$LOG" | tee -a "$OUT"; exit 1; fi
    grep -E '^AUROC|^margin|^self-score spread|^P1 |^P2 |^P3 |FALSIFIER|OUTCOME' "$LOG" | tee -a "$OUT"
  done
done
echo "SELFTHINK COMPLETE" | tee -a "$OUT"
