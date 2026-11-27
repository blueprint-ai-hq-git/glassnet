#!/bin/bash
# ONE VARIABLE: vocabulary 12,000 -> 32,000, spaces still kept. Measured reason: 2.28 pc of the 12k corpus tokens were <unk>, so the
# model was writing sentences with a placeholder in the text. Nothing else changes; own directory, nothing overwritten.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)" || exit 1
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
export PYTHONPATH="$ROOT:$ROOT/lens/scripts"
export CD_KEEP_SPACE=1
export CD_VOCAB=32000
export CHAT_DATA_DIR="$ROOT/data/chat/prepared_sp32"
export OMP_NUM_THREADS=2
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u -c "
import chat_data as cd, numpy as np
d = cd.build(); ids = np.asarray(d['ids'])
unk = int((ids == 0).sum())
print('tokens      :', len(ids))
print('vocab size  :', len(d['vocab']))
print('<unk> tokens:', unk, '= %.2f%%' % (100.0 * unk / len(ids)))
print('vocab entries containing a space:', sum(1 for t in d['vocab'] if ' ' in t), 'of', len(d['vocab']))
txt = ''.join(d['vocab'][i] for i in ids[int(d['bounds'][3]):int(d['bounds'][4])])
print('DECODED:', txt[:180].replace(chr(10), ' / '))
"
echo "PREP-SP32 EXIT=$?"
