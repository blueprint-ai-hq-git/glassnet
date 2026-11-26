#!/bin/bash
# THE FLAG I NEVER SET. Every prior maths run trained on the whole conversation, questions included, so a large share of the
# gradient went to reproducing the question. This run computes the loss on the ASSISTANT TURN ONLY, with the turn end trained.
# Everything else identical to math_explain_v2 (2.4% / 2.0%): corpus, vocab, d=512, window 32, 3 epochs, constant lr 0.4.
# PREDICTION: in-domain held-out answer accuracy rises from 2.3% to at least 6%. FALSIFIER: under 3.5%.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
export PYTHONPATH="/run/media/yahya/HARD DISK 4/GlassNet:/run/media/yahya/HARD DISK 4/GlassNet/lens/scripts:/run/media/yahya/HARD DISK 4/GlassNet/lens/runs/_tmp"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export CHAT_DATA_DIR="/run/media/yahya/HARD DISK 4/GlassNet/data/math/prepared_v2"
echo "=== TRAIN ASSISTANT-ONLY, window 32, 3 epochs ==="; date '+%H:%M:%S'
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/runs/_tmp/train_chat_prefix3.py \
  --d 512 --window 32 --epochs 3 --batch 128 --direct --direct-mode tied --device gpu \
  --assistant-only --train-turn-end --seed 0 --out math_asst --max-windows 900000
echo "TRAIN EXIT=$?"; date '+%H:%M:%S'
