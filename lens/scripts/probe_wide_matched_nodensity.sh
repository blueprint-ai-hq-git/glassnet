#!/usr/bin/env bash
# A/B probe (2026-12-10 17:3x): is the slow start of widematched26_s0 caused by
# --density-topk-concepts 26 (a words-per-concept-ROW budget) rather than by d=302?
#
# Evidence that prompted this:
#   26-slot reference  CHAT30-LOG.txt  d=256 K=26 no density flag  ep1 loss 5.5238 ASST 22.06%
#   42-slot reference  WIDEALL-LOG.txt d=256 K=42 no density flag  ep1 loss 5.5940 ASST 21.14%
#   matched arm        WIDE-MATCHED-LOG.txt d=302 K=26 +density 26 ep1 loss 6.5672 ASST  8.09%
# A model with FEWER parameters (2.19M) cannot be beaten 3x at ep1 by width alone,
# so the density budget is the suspect. This probe keeps every other flag identical to
# the running arm and REMOVES --density-topk-concepts. ONE epoch, throwaway --out.
set -u
ROOT="/run/media/yahya/HARD DISK 4/GlassNet"
cd "$ROOT" || exit 1
PY="$ROOT/.venv-gpu/bin/python3"
TRAIN="$ROOT/lens/runs/_tmp/train_chat_prefix3_density.py"
LOG="$ROOT/lens/runs/_tmp/_probe_nodensity_ab.log"
unset PYTHONPATH PYTHONHOME TC_CONCEPTS
export PYTHONPATH="$ROOT:$ROOT/lens/scripts:$ROOT/lens/runs/_tmp"
export TC_CONCEPTS=chat_concepts_wide
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3
export CHAT_DATA_DIR="$ROOT/data/chat/prepared_bpe"

mkdir -p "$ROOT/lens/runs/_tmp"
{
  echo "=== A/B PROBE start $(date -Iseconds) ==="
  echo "=== same as widematched26_s0 but WITHOUT --density-topk-concepts 26 ==="
  echo "=== compare its ep 1 ASST(by-position) with 8.09% (density arm) and 22.06% (CHAT30 d=256) ==="
} >> "$LOG"

nice -n 19 ionice -c 3 "$PY" "$TRAIN" \
  --d 302 --window 64 --batch 32 --assistant-only \
  --opt relgrad --opt-lr 0.4 --max-windows 400000 \
  --lam-concept 0.6 --seed 0 --epochs 1 --out _probe_nodensity_ab \
  >> "$LOG" 2>&1

echo "=== A/B PROBE exit=$? $(date -Iseconds) ===" >> "$LOG"
