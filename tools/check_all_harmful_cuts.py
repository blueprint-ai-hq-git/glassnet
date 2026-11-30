"""Cut every harmful wire at once and see what the model is worth - the cumulative test, not one wire at a time."""
import sys

sys.path.insert(0, '.')
import numpy as np

from glassnet.api import GlassNet
from glassnet.tensor import to_numpy
from glassnet.wire_view import classify, test_every_wire

m = GlassNet('fashion-mnist', seed=0, out_dir='/tmp/wire2')
m.train(silent=True)
rows, summ = test_every_wire(m.model, m.X_test, m.y_test)
kinds = classify(rows)
before = summ['accuracy_before']

W = np.asarray(to_numpy(m.model.answer.W.data), dtype=np.float64).copy()
cut = [x for x in kinds['harmful'] if x['level'] == 'rule->class']
for x in cut:
    W[x['rule'], x['cls']] = 0.0
m.model.answer.W.data[:] = W.astype(np.float32)
after = m.accuracy()

print('all %d harmful rule->class wires cut at once : %.2f%% -> %.2f%% (%+.2f points)'
      % (len(cut), 100 * before, 100 * after, 100 * (after - before)))
print('lazy wires (%d) cannot move anything by definition: cutting them changes 0 answers'
      % len(kinds['lazy']))
print('share of the answer layer these cuts are: %.1f%% of %d weights'
      % (100.0 * len(cut) / W.size, W.size))
