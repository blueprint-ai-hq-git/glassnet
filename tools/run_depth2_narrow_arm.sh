#!/bin/bash
# WHY did depth help? Two rival explanations for the jump from 87.73 to 88.34: composition (two layers let a name be built from a
# composed feature) or plain capacity (4,160 more parameters). The test separates them: two layers at HALF the width, which has FEWER
# parameters than the one-layer model it beat.
#   one layer, width 64   51,910 params   87.73%
#   two layers, width 32  fewer params    ?      <- this arm
# If this beats 87.73 on fewer parameters, composition is doing the work, not size.
# Bar: 87.73 (one layer, width 64). CPU only, four threads, nice 19, yields to his game.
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
ap.AUTO_PILOT_DEFAULTS.update({'concept_depth':2,'concept_hidden':32})
m=GlassNet('fashion-mnist', seed=$sd, out_dir='runs/d2narrow_s$sd'); m.train(silent=True)
r=m.honesty(verbose=False)
print('RESULT depth2 narrow seed $sd: %.2f%% marg %d cond %d params %d' % (m.accuracy()*100, r['marginal_honest'], r['conditional_honest'], sum(p.data.size for p in m.model.parameters())))
"
done
echo "BAR 87.73 (one layer, width 64, 51910 params)"
