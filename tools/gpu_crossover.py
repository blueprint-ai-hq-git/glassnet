"""WHERE DOES THE GPU START TO PAY?

The measured answer so far is 1.11x at 56,070 parameters, which is why this project runs on CPU. But "the card is useless here" is only true up
to some size, and nobody has measured where the crossover is. This walks the model up in width on both backends and records wall clock and
accuracy, so the claim becomes a curve instead of an impression.

One seed, one configuration, same trainer and same budget per point: only the backend and the width change. A crash is recorded as a result,
not hidden.
"""
import json
import sys
import time

sys.path.insert(0, '.')
import numpy as np

from glassnet import tensor as T
from glassnet.api import GlassNet
import glassnet.autopilot as ap

OUT = '/tmp/crossover.json'
rows = []
for width in (64, 128, 256):
    for backend in ('numpy', 'cupy'):
        ap.AUTO_PILOT_DEFAULTS.update({'concept_depth': 2, 'concept_hidden': width})
        T.set_backend(backend)
        t0 = time.time()
        try:
            m = GlassNet('fashion-mnist', seed=0, out_dir='/tmp/cross_%s_%d' % (backend, width))
            m.train(silent=True)
            acc = m.accuracy() * 100
            params = sum(p.data.size for p in m.model.parameters())
        except Exception as exc:
            acc, params = float('nan'), 0
            print('CROSS width %-4d %-5s FAILED %s' % (width, backend, type(exc).__name__))
        wall = round(time.time() - t0, 1)
        rows.append({'width': width, 'backend': backend, 'accuracy': acc,
                     'params': params, 'wall_s': wall})
        print('CROSS width %-4d %-5s acc %6.2f  params %-8d wall %6.1f s'
              % (width, backend, acc, params, wall))
        json.dump(rows, open(OUT, 'w'), indent=1)

# the verdict, computed from the rows rather than asserted
print()
for width in (64, 128, 256):
    pair = {r['backend']: r for r in rows if r['width'] == width and r['accuracy'] == r['accuracy']}
    if len(pair) == 2:
        n, c = pair['numpy'], pair['cupy']
        speed = n['wall_s'] / c['wall_s'] if c['wall_s'] else float('nan')
        print('WIDTH %-4d params %-8d numpy %6.1f s  cupy %6.1f s  speedup %.2fx'
              % (width, n['params'], n['wall_s'], c['wall_s'], speed))
print('done')
