#!/bin/bash
# Build the BPE prepared corpus. Byte-level: no unknown token exists, which is the defect that made 33.3 pc of the model's
# generated tokens <unk>. Own directory; the word corpora are untouched.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)" || exit 1
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
export BP_MERGES="${1:-6000}"
export OMP_NUM_THREADS=2
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/prep_bpe_corpus.py
echo "PREP-BPE EXIT=$?"; touch lens/runs/PREP-BPE-DONE
