#!/bin/bash
# Is 24 epochs a plateau or another truncation? One change from the best: 24 -> 36 epochs, momentum 0.90, everything else identical.
# Bar: 87.73 (three-seed mean at 24 epochs). CPU only, four threads, nice 19 - the GPU hold runs to 17:00.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)" || exit 1
cd "$ROOT" || exit 1
PY="${GLASSNET_PY:-python3}"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
for sd in 0 1 2; do
  nice -n 19 ionice -c 3 "$PY" -c "
import sys; sys.path.insert(0,'.')
import glassnet.autopilot as ap
from glassnet.api import GlassNet
ap.AUTO_PILOT_DEFAULTS.update({'concept_hidden':64,'momentum':0.9,'max_epochs':36})
m=GlassNet('fashion-mnist', seed=$sd, out_dir='runs/ep36_s$sd'); m.train(silent=True)
r=m.honesty(verbose=False)
print('RESULT ep36 seed $sd: %.2f%% honesty %d/%d marg %d/%d cond' % (m.accuracy()*100, r['marginal_honest'], r['k'], r['conditional_honest'], r['k']))
"
done
echo "BAR 87.73 (24 epochs)"
