#!/bin/bash
# THE PRICE OF HONESTY. Everything in the shipped config has included an exclusivity term (0.5) that pushes each concept neuron to answer
# to its own label rather than a neighbour's. It has never been measured WHAT THAT COSTS at the current best configuration, so this arm
# removes it and changes nothing else: depth 2, width 64, momentum 0.90, 24 epochs.
#   shipped with exclusivity 0.5   88.34%   names 8.3 easy / 7.7 strict
#   this arm, exclusivity 0.0      ?        ?      <- the price, stated as numbers
# If accuracy rises and names fall, honesty is a real cost. If both rise, the term was doing nothing and should be deleted.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)" || exit 1
cd "$ROOT" || exit 1
PY="${GLASSNET_PY:-python3}"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 GLASSNET_EXCL=0.0
for sd in 0 1 2; do
  nice -n 19 ionice -c 3 "$PY" -c "
import sys; sys.path.insert(0,'.')
import glassnet.autopilot as ap
from glassnet.api import GlassNet
ap.AUTO_PILOT_DEFAULTS.update({'concept_depth':2})
m=GlassNet('fashion-mnist', seed=$sd, out_dir='runs/noexcl_s$sd'); m.train(silent=True)
r=m.honesty(verbose=False)
print('RESULT no-exclusivity seed $sd: %.2f%% marg %d cond %d params %d' % (m.accuracy()*100, r['marginal_honest'], r['conditional_honest'], sum(p.data.size for p in m.model.parameters())))
"
done
echo "BAR 88.34 accuracy / 8.3 easy / 7.7 strict (with exclusivity 0.5)"
