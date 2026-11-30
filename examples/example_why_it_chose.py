"""Why did it choose THAT answer, and is the reason real?

Two things are printed here, and the second is the one that was missing from every interpretable model I have seen shipped:

  1. the reasons - which rules fired, which named concepts feed each rule, and what each rule pushed the winning class by;
  2. whether removing those reasons changes the answer, measured against removing random rules of the same size.

A model that prints a beautiful reason whose removal changes nothing is not transparent, it is decorative. This example makes
that difference a number you can check.
"""
import sys

sys.path.insert(0, '.')
import numpy as np

from glassnet.api import GlassNet
from glassnet.tensor import Tensor, to_numpy

LABELS = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
          'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']

net = GlassNet('fashion-mnist', seed=0, out_dir='/tmp/why_it_chose')
net.train(silent=True)
m = net.model
print('held-out accuracy: %.2f%%   parameters: %d   rules: %d'
      % (net.accuracy() * 100, sum(p.data.size for p in m.parameters()), m.R))

W_rule = to_numpy(m.rules.W.data)         # (concepts -> rules)
W_ans = to_numpy(m.answer.W.data)         # (rules -> classes)
b_ans = to_numpy(m.answer.b.data)

print()
print('=' * 78)
print('THE REASONS, ONE IMAGE AT A TIME')
print('=' * 78)
for i in range(3):
    x = net.X_test[i]
    out = m.forward(Tensor(np.asarray(x, dtype=np.float32)[None, :]))
    h = to_numpy(out['concepts'].data)[0]
    r = to_numpy(out['rules'].data)[0]
    logits = to_numpy(out['logits'].data)[0]
    p = int(np.argmax(logits))
    contrib = r * W_ans[:, p]
    order = np.argsort(-np.abs(contrib))[:3]

    print()
    print('image %d   true label %-11s   it says %s'
          % (i, LABELS[int(net.y_test[i])], LABELS[p]))
    for rule in order:
        feds = np.argsort(-np.abs(W_rule[:, rule]))[:3]
        fed = ', '.join('%s (%.2f)' % (m.concept_names[c], h[c]) for c in feds if abs(W_rule[c, rule]) > 1e-4)
        print('  rule %-2d %s   -> pushed %-11s by %+.3f' % (rule, fed, LABELS[p], contrib[rule]))
    # the same deletion by hand, one rule, on this one image
    top = int(order[0])
    W2 = W_ans.copy()
    W2[top, :] = 0.0
    logits2 = b_ans + r @ W2
    print('  delete rule %d and it now says %s'
          % (top, LABELS[int(np.argmax(logits2))]))

print()
print('=' * 78)
print('IS THE REASON REAL?')
print('=' * 78)
rep = net.faithfulness(n=500, seed=0, verbose=True)
