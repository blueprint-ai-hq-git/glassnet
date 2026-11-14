#!/bin/bash
# Retrain the 12,000-entry byte-level BPE after fixing the pre-tokeniser: whitespace now attaches to the following
# chunk, which is what allows merges like " the". Measured before the fix: 1.63 bytes/token vs the word list's 3.20.
# Prediction: the fixed tokeniser reaches at least 2.6 bytes/token on the same held-out text, with round-trip exact.
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
export OPENBLAS_NUM_THREADS=2
echo "=== $(date '+%F %T') training whitespace-aware BPE ==="
nice -n 19 ionice -c3 .venv-gpu/bin/python3 lens/scripts/bpe_from_scratch.py \
  --train data/bpe/sample12.txt --vocab 12000 --max-bytes 12000000 --out data/bpe/bpe_v12000_sp.json || exit 1
echo "=== $(date '+%F %T') comparing old vs new ==="
nice -n 19 ionice -c3 .venv-gpu/bin/python3 tools/bpe_compare.py || exit 1
echo "=== $(date '+%F %T') BPE V2 DONE ==="
