#!/bin/bash
# THE MATCHED A/B: does OUR training method learn faster than the standard loop, at identical size, data and steps?
#
# WHY THIS EXISTS
# The trainer's own source says it plainly (tools/train_chat_prefix3.py, method block):
#   "--opt defaulted to sgd and --gates defaulted to off, so every run reported until now trained on the old loop with
#    our method switched off."
# So every number on the public page so far is the STANDARD loop. Our method - our step rule (relgrad), our memorisation
# gate and our agreement gate - has a single switch that has never been the thing doing the training. This launcher
# measures it properly: the same model, the same corpus, the same seed, the same batch, the same epochs, the same window
# count, and the ONLY difference is --method.
#
# WHAT IS MEASURED
#   learning speed  epochs (and windows seen) needed to reach the standard arm's own final training loss, paired by seed
#   final quality   held-out perplexity (val_ppl) and assistant-token accuracy (val_asst_acc) at the matched budget
#
# BARS, written before any number exists:
#   PRIMARY   our method reaches the standard arm's final training loss in at most 90% of the epochs (a 10% faster
#             learner), in 3 of 3 seeds.
#   SECONDARY final held-out perplexity no worse than the standard arm by more than 2%.
# FALSIFIER   our method is slower, or worse on held-out perplexity by more than 2%, in 2 or more of 3 seeds. Then the
#             honest public statement is that our method does not learn faster at this size, and the arm is published as
#             a negative with its numbers - the same as every other failed lever on this project.
#
# SEEDS ARE PAIRED. Every arm is compared to the standard arm at the SAME seed, never by arm means (project rule).
set -uo pipefail
# ROOT is the DATA tree, which is not necessarily where this script lives: the published tree carries the code,
# the project disk carries the corpus and the run outputs. GLASSNET_ROOT lets a wrapper name the data tree.
ROOT="${GLASSNET_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}" || exit 1
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
export PYTHONPATH="$ROOT:$ROOT/lens/scripts:$ROOT/lens/runs/_tmp"
export CHAT_DATA_DIR="$ROOT/data/chat/prepared_bpe"
export TC_CONCEPTS="chat_concepts_wide"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2

PY="$ROOT/.venv-gpu/bin/python3"
[ -x "$PY" ] || PY="$(command -v python3)"
"$PY" -c "import numpy" 2>/dev/null || { echo "REFUSING: $PY cannot import numpy" >&2; exit 2; }
TR="${GLASSNET_TRAINER:-$ROOT/tools/train_chat_prefix3.py}"
[ -f "$TR" ] || { echo "REFUSING: trainer not found at $TR" >&2; exit 2; }

echo "=== MATCHED A/B: our method vs the standard loop ==="; date '+%Y-%m-%d %H:%M:%S'
for SEED in 0 1 2; do
  for METHOD in standard ours; do
    TAG="ab_${METHOD}_s${SEED}"
    echo "--- $TAG  method=$METHOD  seed=$SEED  $(date '+%H:%M:%S')"
    nice -n 19 ionice -c3 "$PY" -u "$TR" \
      --d 256 --window 64 --epochs 4 --batch 32 --device gpu \
      --assistant-only --seed "$SEED" --out "$TAG" --max-windows 120000 \
      --method "$METHOD" 2>&1 | tail -25
    echo "  EXIT=$? $TAG"
  done
done
date '+%Y-%m-%d %H:%M:%S'
echo "=== A/B COMPLETE: read lens/runs/chat/ab_*_history.jsonl ==="
touch "$ROOT/lens/runs/AB-METHOD-DONE"
