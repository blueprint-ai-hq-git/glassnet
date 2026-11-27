#!/bin/bash
# DATA-VOLUME ARM. Rebuild the space-preserving corpus WITH the oasst2 english human conversations added (Apache-2.0, on disk).
# Reason: the 20-epoch run peaked at epoch 6 (VAL ppl 247.05) and then overfit to 322.75, so more epochs hurt and the binding
# constraint is data quantity. Own directory; nothing overwritten.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)" || exit 1
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
export PYTHONPATH="$ROOT:$ROOT/lens/scripts"
export CD_KEEP_SPACE=1
export CD_EXTRA=1
export CD_VOCAB=12000
export CHAT_DATA_DIR="$ROOT/data/chat/prepared_sp_big"
export OMP_NUM_THREADS=2
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u -c "
import chat_data as cd, numpy as np
d = cd.build(); ids = np.asarray(d['ids'])
unk = int((ids == 0).sum())
print('conversations:', len(d['bounds']) - 1)
print('tokens       :', len(ids))
print('vocab size   :', len(d['vocab']))
print('<unk> tokens :', unk, '= %.2f%%' % (100.0 * unk / len(ids)))
print('vocab entries with a space:', sum(1 for t in d['vocab'] if ' ' in t), 'of', len(d['vocab']))
"
echo "PREP-SP-BIG EXIT=$?"
