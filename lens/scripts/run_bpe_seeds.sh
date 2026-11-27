#!/bin/bash
# SEED REPLICATION for the BPE result. One seed is not a result: seed 0 gave 1.586 bits per character against the word
# tokeniser's 1.793. This repeats the identical arm at seeds 1 and 2 (sequential - one GPU job at a time) and reports the
# held-out ppl so bits/char can be computed for each.
# PREDICTION: every seed at or below 1.64 bits per character (seed 0 was 1.586).
# FALSIFIER: any seed above 1.75 means the word tokeniser is not beaten and seed 0 was luck.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)" || exit 1
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
export PYTHONPATH="$ROOT:$ROOT/lens/scripts:$ROOT/lens/runs/_tmp"
export CHAT_DATA_DIR="$ROOT/data/chat/prepared_bpe"
export TC_CONCEPTS="chat_concepts_wide"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
for S in 1 2; do
  echo "=== BPE seed $S ==="; date '+%H:%M:%S'
  nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/runs/_tmp/train_chat_prefix3.py \
    --d 512 --window 128 --epochs 6 --lr-decay 0.8 --batch 32 --device gpu \
    --assistant-only --seed $S --out english_bpe_s$S --max-windows 400000 --report-sample 1
  echo "SEED $S EXIT=$?"
done
date '+%H:%M:%S'; touch lens/runs/BPE-SEEDS-DONE
