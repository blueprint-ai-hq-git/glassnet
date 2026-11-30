"""WHERE DO ITS ERRORS ACTUALLY LIVE?

Every accuracy number so far is a single mean. A mean hides whether the model is uniformly mediocre or excellent on eight classes and broken on two -
and those two different worlds call for opposite next moves (more capacity versus a targeted fix). This costs one forward pass and no training.

Reports: per-class accuracy, the confusion pairs that carry most of the errors, how much of ALL error sits in the top 5 and top 10 pairs, and whether the
errors are spread evenly or concentrated (a Herfindahl-style concentration share), with counts beside every rate.
"""
import json
import sys

sys.path.insert(0, '.')
import numpy as np

from glassnet.api import GlassNet
from glassnet.tensor import to_numpy

LABELS = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
          'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']

m = GlassNet('fashion-mnist', seed=0, out_dir='/tmp/confusion')
m.train(silent=True)
net = m.model
X, y = m.X_test, m.y_test

pred = []
for i in range(0, len(X), 512):
    lg = to_numpy(net.predict(np.asarray(X[i:i + 512], dtype=np.float32))['logits'].data)
    pred.extend(lg.argmax(axis=1).tolist())
pred = np.asarray(pred)

cm = np.zeros((10, 10), dtype=int)
for t, p in zip(y, pred):
    cm[int(t), int(p)] += 1
total = int(cm.sum())
errors = int(total - np.trace(cm))
acc = float(np.trace(cm) / total)

print('held out %d images, accuracy %.2f%%, errors %d' % (total, 100 * acc, errors))
print()
print('%-12s %-8s %-8s %s' % ('class', 'correct', 'total', 'accuracy'))
for c in range(10):
    n = int(cm[c].sum())
    print('%-12s %-8d %-8d %.2f%%' % (LABELS[c], int(cm[c, c]), n, 100 * cm[c, c] / max(n, 1)))

pairs = []
for t in range(10):
    for p in range(10):
        if t != p and cm[t, p] > 0:
            pairs.append((int(cm[t, p]), t, p))
pairs.sort(reverse=True)
print()
print('the error pairs that carry the most damage:')
for n, t, p in pairs[:8]:
    print('  %-11s read as %-11s %5d errors  (%.1f%% of all error)' % (LABELS[t], LABELS[p], n, 100 * n / max(errors, 1)))
top5 = sum(n for n, _, _ in pairs[:5])
top10 = sum(n for n, _, _ in pairs[:10])
shares = np.array([n for n, _, _ in pairs], dtype=float) / max(errors, 1)
conc = float((shares ** 2).sum())
print()
print('top 5 pairs carry %d of %d errors (%.1f%%)' % (top5, errors, 100 * top5 / max(errors, 1)))
print('top 10 pairs carry %d of %d errors (%.1f%%)' % (top10, errors, 100 * top10 / max(errors, 1)))
print('concentration (sum of squared pair shares) %.4f  - 1.0 means all error in one pair, 0.01 means spread over 100 pairs' % conc)
json.dump({'accuracy': acc, 'errors': errors, 'confusion': cm.tolist(),
           'top_pairs': [{'n': n, 'true': LABELS[t], 'pred': LABELS[p]} for n, t, p in pairs[:10]],
           'top5_share': top5 / max(errors, 1), 'top10_share': top10 / max(errors, 1),
           'concentration': conc}, open('/tmp/confusion.json', 'w'), indent=1)
print()
print('OUTCOME confusion COMPLETE')
