#!/bin/bash
# LEARNING-RULE ARM. He asked for accuracy through better learning while staying small, not through size.
# Base is the best-known config: 30 rules, concept head hidden 64, exclusivity 0.5, which scored 85.75%.
# ONE change: heavy-ball momentum 0.9 inside our own optimiser. Everything else identical.
# Bar: beat 85.75%. CPU only, four threads, nice 19, so his machine and Roblox stay smooth.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)" || exit 1
cd "$ROOT" || exit 1
PY="${GLASSNET_PY:-python3}"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export GLASSNET_EXCL=0.5
MOM="${1:-0.9}"
nice -n 19 ionice -c 3 "$PY" -c "
import sys; sys.path.insert(0,'.')
import glassnet.autopilot as ap
from glassnet.api import GlassNet
ap.AUTO_PILOT_DEFAULTS['concept_hidden'] = 64
ap.AUTO_PILOT_DEFAULTS['momentum'] = float('$MOM')
m = GlassNet('fashion-mnist', out_dir='runs/mom_$MOM')
m.train(silent=True)
print('TEST ACCURACY: %.2f%%' % (m.accuracy()*100))
rep = m.honesty(verbose=False)
print('honesty marginal %d of %d, conditional %d of %d' % (rep['marginal_honest'], rep['k'], rep['conditional_honest'], rep['k']))
print('params:', sum(p.data.size for p in m.model.parameters()))
"
echo "BAR: 85.75 (30 rules, no momentum)"
