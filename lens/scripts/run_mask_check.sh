#!/usr/bin/env bash
# MASK EQUIVALENCE CHECK (2026-12-04)
#
# The assistant mask was extracted from the trainer into lens/asst_mask.py so that assistant accuracy
# can be recomputed outside a training run. Its self-test refused, because the only logged fraction
# (71.05%) came from the OLD 294M-token word corpus while the extraction was measured on the BPE
# corpus and gave 83.38%. Nothing on disk records the trainer's own fraction for the BPE corpus - the
# startup block of those runs was never saved - so the only way to compare like with like is to make
# the trainer print it now, on the same corpus and the same number of windows.
#
# This runs one epoch on a deliberately tiny window budget so the startup block appears quickly.
# It trains a throwaway model; nothing here is a result, and its accuracy must not be published.
set -uo pipefail
ROOT="${GLASSNET_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$ROOT" || exit 2
unset PYTHONPATH PYTHONHOME
# FIRST ATTEMPT FAILED 11:16: the trainer died on "No module named chat_concepts" because this script
# unset PYTHONPATH and never restored the PROJECT's path. The project's launchers set a project
# PYTHONPATH after unsetting the host's; this now does the same, and refuses if the import still fails.
export PYTHONPATH="$ROOT:$ROOT/lens/scripts:$ROOT/lens/runs/_tmp"
PY="$ROOT/.venv-gpu/bin/python3"; [ -x "$PY" ] || PY=python3
"$PY" -c "import numpy" 2>/dev/null || { echo "REFUSING: no numpy in $PY" >&2; exit 3; }
"$PY" -c "import chat_concepts" 2>/dev/null || { echo "REFUSING: chat_concepts not importable" >&2; exit 3; }
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export CHAT_DATA_DIR="$ROOT/data/chat/prepared_bpe"

LOG="$ROOT/lens/runs/chat/MASKCHECK.txt"
rm -f "$ROOT/lens/runs/chat/MASKCHECK-DONE"
: > "$LOG"
echo "=== mask equivalence check start $(date '+%F %T') ===" >> "$LOG"
echo "corpus: $CHAT_DATA_DIR" >> "$LOG"

nice -n 19 ionice -c 3 "$PY" lens/runs/_tmp/train_chat_prefix3.py \
    --d 256 --window 64 --epochs 1 --batch 32 --max-windows 4000 \
    --assistant-only --seed 0 --opt relgrad --opt-lr 0.4 --out _maskcheck >> "$LOG" 2>&1
rc=$?
echo "--- trainer exit=$rc end $(date '+%F %T')" >> "$LOG"

echo "" >> "$LOG"
# compare the trainer's OWN counts, parsed as exact integers, not a percentage rounded to 0.1
LINE=$(grep -m1 'BY POSITION' "$LOG" || true)
if [ -z "$LINE" ]; then
    echo "=== NO TRAINER FRACTION PRINTED - cannot compare, this is not a verdict $(date '+%F %T') ===" >> "$LOG"
    touch "$ROOT/lens/runs/chat/MASKCHECK-DONE"; exit 5
fi
NUM=$(printf '%s' "$LINE" | sed -E 's#.*: ([0-9,]+)/([0-9,]+) training targets.*#\1#'); NUM=${NUM//,/}
TOT=$(printf '%s' "$LINE" | sed -E 's#.*: ([0-9,]+)/([0-9,]+) training targets.*#\2#'); TOT=${TOT//,/}
FRAC=$(awk -v n="$NUM" -v t="$TOT" 'BEGIN{ if (t>0) printf "%.6f", n/t; else print "0" }')
echo "trainer: $NUM of $TOT assistant targets = $FRAC" >> "$LOG"
echo "=== extracted mask, same window budget ===" >> "$LOG"
nice -n 19 ionice -c 3 "$PY" lens/asst_mask.py --max-windows 4000 --expect-frac "$FRAC" >> "$LOG" 2>&1
rc2=$?
echo "--- extraction exit=$rc2 end $(date '+%F %T')" >> "$LOG"

echo "=== mask equivalence check COMPLETE $(date '+%F %T') ===" >> "$LOG"
touch "$ROOT/lens/runs/chat/MASKCHECK-DONE"
