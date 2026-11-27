#!/bin/bash
# SEED REPLICATION at 12 epochs. The 12-epoch arm is ONE seed (ASST ppl 52.17, acc 50.18 pc, 1.467 bits/char vs 1.587 at 6
# epochs). One seed is not a result, so repeat identical at seeds 1 and 2 before anything is claimed or published.
# PREDICTION: every seed at or below 1.55 bits per character (12 epochs seed 0 measured 1.467).
# FALSIFIER: any seed above 1.60 means the longer schedule gain does not replicate and the 6-epoch replicated figure stands.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)" || exit 1
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
export PYTHONPATH="$ROOT:$ROOT/lens/scripts:$ROOT/lens/runs/_tmp"
export CHAT_DATA_DIR="$ROOT/data/chat/prepared_bpe"
export TC_CONCEPTS="chat_concepts_wide"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
for S in 1 2; do
  echo "=== BPE 12 epochs seed $S ==="; date '+%H:%M:%S'
  nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/runs/_tmp/train_chat_prefix3.py \
    --d 512 --window 128 --epochs 12 --lr-decay 0.9 --batch 32 --device gpu \
    --assistant-only --seed $S --out english_bpe12_s$S --max-windows 400000 --report-sample 1
  echo "SEED $S EXIT=$?"
done
date '+%H:%M:%S'; touch lens/runs/BPE12-SEEDS-DONE
