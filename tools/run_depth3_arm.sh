#!/bin/bash
# Is depth a dial with an optimum like momentum, or is more better? One change from the depth-2 best: a THIRD hidden layer.
# The first attempt at this returned bit-identical numbers to depth 2 and the parameter count did not move, which meant the knob was fake -
# only one extra layer was ever built whatever the setting said. Fixed to a real stack (gates 1/2/3 give 6387/6459/6531 parameters in a
# three-concept test model) and this arm re-asks the question against the true depth-2 baseline of 88.34 +- 0.22.
# Bar: 88.34. CPU only, four threads, nice 19 - his game window is open and this must not compete with it.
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
ap.AUTO_PILOT_DEFAULTS.update({'concept_depth':3})
m=GlassNet('fashion-mnist', seed=$sd, out_dir='runs/depth3b_s$sd'); m.train(silent=True)
r=m.honesty(verbose=False)
print('RESULT depth3 real seed $sd: %.2f%% marg %d cond %d params %d' % (m.accuracy()*100, r['marginal_honest'], r['conditional_honest'], sum(p.data.size for p in m.model.parameters())))
"
done
echo "BAR 88.34 (two layers)"
