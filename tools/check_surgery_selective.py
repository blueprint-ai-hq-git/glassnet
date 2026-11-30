"""Cut only the wires that fire when the answer is wrong, and report honestly whether that repairs anything."""
import sys
sys.path.insert(0, '.')
import numpy as np
from glassnet.api import GlassNet
from glassnet.surgery import accuracy, repair_by_selective_cutting

m = GlassNet('fashion-mnist', seed=0, out_dir='/tmp/surgery2')
m.train(silent=True)
net = m.model
X, y = m.X_test, m.y_test
order = np.random.default_rng(0).permutation(len(X))
half = len(order) // 2
Xa, ya = X[order[:half]], y[order[:half]]
Xb, yb = X[order[half:]], y[order[half:]]
print('model %.2f%% held out, %d parameters, %d rules' % (100 * accuracy(net, X, y), sum(p.data.size for p in net.parameters()), net.R))
base = accuracy(net, Xb, yb)
print('eval split baseline %.2f%%' % (100 * base))
for min_sel in (0.80, 0.60, 0.40):
    for n_cuts in (5, 15):
        o = repair_by_selective_cutting(net, Xa, ya, Xb, yb, n_cuts=n_cuts, seed=1, min_sel=min_sel, verbose=False)
        real = [w for w in o["wires_cut"] if w["selectivity"] >= min_sel]
        print('  selectivity >= %.2f, %2d cuts: %d wires qualified -> %.2f%% (%+.2f)  control %.2f%% (%+.2f)'
              % (min_sel, n_cuts, len(real), 100 * o["accuracy_after_cut"], 100 * o["delta_cut"],
                 100 * o["accuracy_after_control_cut"], 100 * o["delta_control"]))
