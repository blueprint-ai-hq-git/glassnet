#!/bin/bash
# TIED ANSWERS WITH A WIDER CONCEPT CHANNEL. Under TIED the answer matrix has rank <= C, so with 11 concepts the layer can
# only produce 11 independent directions for 12,002 outputs - a hard channel width that plausibly explains the -2.83 point
# cost of tying. This arm keeps everything else identical and widens the facet set to up to 24 concepts (prevalence-filtered).
# PREDICTION: accuracy recovers at least 1.2 of the 2.83 points lost to tying (i.e. >= 13.5%); rank of the saved answer
# matrix equals the kept concept count; concept honesty stays at or above 78%.
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
export OPENBLAS_NUM_THREADS=2
export CHAT_DATA_DIR="$PWD/data/chat/prepared_mix_ctrl_honest"
LOG=lens/runs/RULES-TIED24.txt
{
for SD in 0 1 2; do
  echo "=== $(date '+%F %T') TIED answers, wider concept set (up to 24), 24 rules, SEED $SD ==="
  STEPS=3000 LR=0.03 POOL=both FACET=1 FACET_SEL=1 FACET_C=24 CROSSFACET=1 RULES=24 AR_L1=0.02 TIED=1 \
    CONC_HI=5.0 CONC_LO=1.0 CONC_WARM=800 SEED=$SD TAG=tied24_s$SD \
    nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/scripts/train_rules.py
done
echo "=== $(date '+%F %T') TIED24 ALL SEEDS DONE ==="
} > $LOG 2>&1
