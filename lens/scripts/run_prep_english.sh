#!/bin/bash
# Rebuild the chat corpus with a tokeniser that KEEPS SPACES. Writes to its own directory so no existing prepared corpus or
# checkpoint is touched, and the old tokeniser stays the default for every earlier run.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)" || exit 1
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
export PYTHONPATH="$ROOT:$ROOT/lens/scripts"
export CD_KEEP_SPACE=1
export CHAT_DATA_DIR="$ROOT/data/chat/prepared_sp"
export OMP_NUM_THREADS=2
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u -c "
import chat_data as cd
d = cd.build()
print('conversations:', len(d['bounds']) - 1)
print('tokens       :', len(d['ids']))
print('vocab size   :', len(d['vocab']))
sp = sum(1 for t in d['vocab'] if ' ' in t)
print('vocab entries containing a space:', sp, 'of', len(d['vocab']))
txt = ''.join(d['vocab'][i] for i in d['ids'][int(d['bounds'][3]):int(d['bounds'][4])])
print('spaces in a decoded conversation:', txt.count(' '))
print('DECODED:', txt[:200])
"
echo "PREP-ENGLISH EXIT=$?"
