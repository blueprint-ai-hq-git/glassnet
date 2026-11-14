#!/bin/bash
# BPE v3: 40 MB of mixed text (hh + oasst1 + code) and 16,000 pieces, to separate "not enough text" from
# "vocabulary too small". v2 gave 1.76 bytes/token at 12,000 pieces where my prediction said 2.6.
# PREDICTION before the run: >= 2.4 bytes/token on the same held-out oasst1 text.
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
export OPENBLAS_NUM_THREADS=2
LOG=lens/runs/BPE-V3.txt
{
echo "=== $(date '+%F %T') building 40 MB mixed sample ==="
nice -n 19 ionice -c3 .venv-gpu/bin/python3 tools/make_bpe_sample40.py || exit 1
echo "=== $(date '+%F %T') training 16,000-piece BPE ==="
nice -n 19 ionice -c3 .venv-gpu/bin/python3 lens/scripts/bpe_from_scratch.py \
  --train data/bpe/sample40.txt --vocab 16000 --max-bytes 40000000 --out data/bpe/bpe_v16000.json || exit 1
echo "=== $(date '+%F %T') BPE V3 DONE rc=$? ==="
} >> $LOG 2>&1
