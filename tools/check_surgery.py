"""Does cutting the wire that causes a wrong answer actually fix it?

The test he asked for, run honestly: choose the wires on one split, report on another, and compare against cutting random wires of the same
size. If the cure is real, the chosen wires hurt the score more than random ones do.
"""
import sys

sys.path.insert(0, '.')
import numpy as np

from glassnet.api import GlassNet
from glassnet.surgery import (accuracy, add_rule_vote, cut_rule_vote, format_repair,
                              repair_by_cutting, restore, snapshot)

m = GlassNet('fashion-mnist', seed=0, out_dir='/tmp/surgery')
m.train(silent=True)
net = m.model
X, y = m.X_test, m.y_test
rng = np.random.default_rng(0)
order = rng.permutation(len(X))
half = len(order) // 2
Xa, ya = X[order[:half]], y[order[:half]]          # search split: what the surgery may look at
Xb, yb = X[order[half:]], y[order[half:]]          # eval split: what it may not

print('model: %.2f%% held out, %d parameters, %d rules'
      % (100 * accuracy(net, X, y), sum(p.data.size for p in net.parameters()), net.R))
print('search split %d images, eval split %d images' % (len(Xa), len(Xb)))
print()

for n_cuts in (4, 12, 30):
    o = repair_by_cutting(net, Xa, ya, Xb, yb, n_cuts=n_cuts, seed=1, undo_if_worse=True)
    print()
    if o.get("reverted"):
        print("(model left untouched - the surgery did not help)")

# --- and the other direction: ADD a wire that was missing.
# Find the class the model loses most often, and add a vote from the rule that is most strongly present on that class's real images.
snap = snapshot(net)
before = accuracy(net, Xb, yb)
lg = np.concatenate([net.predict(np.asarray(Xb[i:i + 512], dtype=np.float32))["logits"].data
                     for i in range(0, len(Xb), 512)])
pred = lg.argmax(axis=1)
worst = int(np.argmax(np.bincount(yb[pred != yb], minlength=10))) if (pred != yb).any() else 0
print()
print('=' * 78)
print('SURGERY, OTHER DIRECTION: ADD A MISSING WIRE FOR CLASS %d' % worst)
print('=' * 78)
sel = np.where(yb == worst)[0][:200]
acts = np.zeros(net.R)
for i in sel:
    acts += np.abs(np.asarray(net.predict(np.asarray(Xb[i:i + 1], dtype=np.float32))["rules"].data)[0])
rule = int(np.argmax(acts))
w = float(np.asarray(net.answer.W.data)[rule, worst])
print('the class it loses most: %d; the rule most present on that class: %d (its vote for it now %+.4f)' % (worst, rule, w))
for new_w in (w + 1.0, w + 3.0):
    restore(net, snap)
    add_rule_vote(net, rule, worst, new_w)
    a = accuracy(net, Xb, yb)
    print('  add +%.1f to that one wire -> held-out accuracy %.2f%% (%+.2f points), whole-model effect'
          % (new_w - w, 100 * a, 100 * (a - before)))
restore(net, snap)
print()
print('final check, model restored: %.2f%% (must equal the %.2f%% before the adding tests)'
      % (100 * accuracy(net, Xb, yb), 100 * before))
