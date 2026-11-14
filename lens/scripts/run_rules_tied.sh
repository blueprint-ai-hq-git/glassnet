#!/bin/bash
# TIED ANSWERS: rule->answer rows become the sum of the rule's own concept output rows (Ao, C x V) instead of a free R x V
# block. Single change against the 24-rule arm (15.08% +/- 0.46 over 3 seeds, every rule load-bearing, median 0.358).
# Why: six levers on the concept vocabulary moved nothing, because the unfaithful part was never the concepts - it was that a
# rule's push direction is an arbitrary 12,002-dim vector. Tying makes the explanation complete: "rule #k pushes 'x' because
# concept A pushes 'x' and concept B does not" is then checkable from the numbers.
# PREDICTION: accuracy within 0.9 points of 15.08%; every rule still load-bearing (median per-rule ablation loss >= 0.15);
# and for the first time a rule's push direction decomposes exactly into its two concepts' rows (checkable, exact, not fitted).
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
export OPENBLAS_NUM_THREADS=2
export CHAT_DATA_DIR="$PWD/data/chat/prepared_mix_ctrl_honest"
LOG=lens/runs/RULES-TIED.txt
{
for SD in 0 1 2; do
  echo "=== $(date '+%F %T') TIED answers, 24 rules, 11 facet concepts, SEED $SD ==="
  STEPS=3000 LR=0.03 POOL=both FACET=1 FACET_SEL=1 CROSSFACET=1 RULES=24 AR_L1=0.02 TIED=1 \
    CONC_HI=5.0 CONC_LO=1.0 CONC_WARM=800 SEED=$SD TAG=tied_s$SD \
    nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/scripts/train_rules.py
done
echo "=== $(date '+%F %T') TIED ALL SEEDS DONE ==="
} > $LOG 2>&1
