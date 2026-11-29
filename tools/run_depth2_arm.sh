#!/bin/bash
# DEPTH ARM. Accuracy is at 87.73 +-0.20 and both width levers are exhausted (60 rules 85.34, adaptive step 84.93), so the next single change
# is depth in the concept head: a second hidden layer, so a named readout can be a composition of features rather than one projection.
# Everything else identical to the best config: momentum 0.90, 24 epochs, concept hidden 64, exclusivity 0.5.
# Bar: 87.73 (three-seed mean). Gradients verified exact first: all six layers PASS at 3e-10 or better in float64.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)" || exit 1
cd "$ROOT" || exit 1
PY="${GLASSNET_PY:-python3}"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 GLASSNET_EXCL=0.5
for sd in 0 1 2; do
  nice -n 19 ionice -c 3 "$PY" -c "
import sys; sys.path.insert(0,'.')
import glassnet.autopilot as ap
from glassnet.api import GlassNet
ap.AUTO_PILOT_DEFAULTS.update({'concept_depth':2})
m=GlassNet('fashion-mnist', seed=$sd, out_dir='runs/depth2_s$sd'); m.train(silent=True)
r=m.honesty(verbose=False)
print('RESULT depth2 seed $sd: %.2f%% honesty %d/%d marg %d/%d cond params %d' % (m.accuracy()*100, r['marginal_honest'], r['k'], r['conditional_honest'], r['k'], sum(p.data.size for p in m.model.parameters())))
"
done
echo "BAR 87.73"
