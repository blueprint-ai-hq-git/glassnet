#!/bin/bash
# HONEST CONCEPT SET: only the 12 concepts whose TRAIN-split linear probe said the input can support them. The probe saw
# train windows only, so choosing them cannot leak the held-out split into the gate.
# Evidence that pushed this: the full 36-row table shows honesty is NOT explained by rarity (pearson -0.021, spearman
# +0.114 over 36 concepts) and 15 of 36 neurons predict someone else's label better than their own. What separates honest
# concepts is being rare AND unambiguous (values 85-99.5%) versus common words like 'is' 49.7% and 'for' 50.8%.
# PREDICTION: balanced concept honesty on held-out at or above 90%, and token accuracy BETWEEN 8% and 14% - below the
# 19.68% of the 36-concept model, because 12 rare concepts carry less predictive signal. If accuracy holds above 15% the
# honest set is free; if it lands under 8% the honest set is too thin to predict with.
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
export OPENBLAS_NUM_THREADS=2
export CHAT_DATA_DIR="$PWD/data/chat/prepared_mix_ctrl_honest"
LOG=lens/runs/RULES-HONEST12.txt
{
echo "=== $(date '+%F %T') HONEST 12 concepts (train-probe selected), both inputs, 1x concept loss, 3000 steps ==="
STEPS=3000 LR=0.03 POOL=both RICH=1 SEL=1 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/scripts/train_rules.py
echo "=== $(date '+%F %T') HONEST12 DONE rc=$? ==="
} >> $LOG 2>&1
