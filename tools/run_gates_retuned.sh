#!/bin/bash
# RETUNED GATES AT SIX EPOCHS - can a sanely tuned safety gate keep what we gained and stop the overfitting we measured?
#
# Established today, all at d256 / window 64 / batch 32 / 120k windows, seeds paired:
#   four epochs:  our step rule 4.142 +-0.005 train loss, 297.01 held-out ppl, 24.47% acc, 16-33% fewer steps than plain SGD
#   six epochs:   our step rule 3.318 +-0.009 train loss, 431.7 held-out ppl, 27.15% acc  vs plain SGD 3.682 +-0.009, 358.3 ppl, 25.61% acc
# The step saving holds at six epochs (ratio 1.189, 3 of 3 seeds), but the held-out perplexity REVERSES: at four epochs ours was better (297.01 vs 299.03),
# at six it is worse (431.7 vs 358.3) while train loss and accuracy stay ahead. So our rule is a faster in-sample learner that also overfits faster.
#
# The gates exist exactly for that, and this morning's diagnosis says they were mis-tuned rather than wrong: with tolerance 0.0 the agreement gate refused
# 68.7% of steps because the metric's own step-to-step noise (sd 0.0061) decided the sign, and the gap gate refused 88.0%. Measured against the logged values,
# agreement tolerance 0.01 would accept 94.6% of steps and gap tolerance 1.0 would accept 95.4%.
#
# This arm runs exactly that, at six epochs, against the gates-off six-epoch arm already measured.
#
# PROVENANCE FIX (2026-12-02): the first attempt at this arm was interrupted at seed 0 epoch 3 and its history is kept as gatesT_s0_*. A relaunch that reuses the
# same tag APPENDS into that same history file, which silently merges two different runs into one curve. The tag is now gatesT2_s*, so a re-run writes beside the
# old artefact instead of into it. The interrupted run is not deleted: gatesT_s0_history.jsonl stands as the record of a run that was stopped.
# BARS, written before any number exists (gates-off six-epoch reference: train loss 3.318, ppl 431.7, acc 27.15%):
#   WIN      retuned gates bring held-out ppl at or below 380 (within 6% of plain SGD's 358.3) while keeping train loss within 0.15 of 3.318 and
#            accuracy at or above 26.5%.
#   PARTIAL  ppl improves but misses 380, or accuracy falls below 26.5% while ppl improves.
#   LOSS     ppl does not improve at all, or accuracy falls below 25.6% (plain SGD's level). Then a gate at one standard deviation is still too expensive and
#            the honest statement is that this safety mechanism does not pay at this size.
set -uo pipefail
ROOT="${GLASSNET_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}" || exit 1
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
export PYTHONPATH="$ROOT:$ROOT/lens/scripts:$ROOT/lens/runs/_tmp"
export CHAT_DATA_DIR="$ROOT/data/chat/prepared_bpe"
export TC_CONCEPTS="chat_concepts_wide"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
PY="$ROOT/.venv-gpu/bin/python3"; [ -x "$PY" ] || PY="$(command -v python3)"
"$PY" -c "import numpy" 2>/dev/null || { echo "REFUSING: interpreter has no numpy" >&2; exit 2; }
TR="${GLASSNET_TRAINER:-$ROOT/tools/train_chat_prefix3.py}"
[ -f "$TR" ] || { echo "REFUSING: trainer missing" >&2; exit 2; }
echo "=== RETUNED GATES, SIX EPOCHS ==="; date '+%Y-%m-%d %H:%M:%S'
for SEED in 0 1 2; do
  TAG="gatesT2_s${SEED}"
  echo "--- $TAG  relgrad 0.4, agreement tol 0.01, gap tol 1.0  seed=$SEED  $(date '+%H:%M:%S')"
  nice -n 19 ionice -c3 "$PY" -u "$TR"     --d 256 --window 64 --epochs 6 --batch 32 --device gpu --assistant-only     --seed "$SEED" --max-windows 120000 --out "$TAG"     --opt relgrad --opt-lr 0.4 --gates gap+agreement --gate-variant ema_band --gate-tol 1.0     --agree-variant vs_probe --agree-tol 0.01
  echo "  EXIT=$? $TAG"
done
date '+%Y-%m-%d %H:%M:%S'
echo "=== RETUNED GATES COMPLETE ==="
touch "$ROOT/lens/runs/GATEST-DONE"
