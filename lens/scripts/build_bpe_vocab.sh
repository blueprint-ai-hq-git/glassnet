#!/bin/bash
# Build the real 12,000-entry byte-level BPE vocabulary from our own text, then gate it.
#
# Why 12,000 and not more: the word vocabulary it replaces is 12,002 entries and costs 6.15M embedding parameters.
# Keeping the same size means the comparison is fair - whatever changes is the tokeniser, not the parameter budget.
# Why in the background: 11,744 merges is ~20x the 600-merge smoke test that took 1s, and the interactive cells have a
# 300s ceiling.
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
export OPENBLAS_NUM_THREADS=2
echo "=== $(date '+%F %T') building BPE sample ==="
nice -n 19 ionice -c3 .venv-gpu/bin/python3 tools/make_bpe_sample.py || exit 1
echo "=== $(date '+%F %T') training 12,000-entry BPE ==="
nice -n 19 ionice -c3 .venv-gpu/bin/python3 lens/scripts/bpe_from_scratch.py \
  --train data/bpe/sample12.txt --vocab 12000 --max-bytes 12000000 --out data/bpe/bpe_v12000.json || exit 1
echo "=== $(date '+%F %T') gating the real vocabulary ==="
nice -n 19 ionice -c3 .venv-gpu/bin/python3 tools/bpe_gate_v12.py || exit 1
echo "=== $(date '+%F %T') BPE BUILD DONE ==="
