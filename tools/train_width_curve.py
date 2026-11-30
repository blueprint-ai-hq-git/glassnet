"""WHERE DOES WIDTH SATURATE?

Every other accuracy lever has now been measured and exhausted: more rules does nothing, depth beyond two layers does nothing, six extra concept labels make it
worse, position augmentation buys shift robustness at a cost in clean accuracy, and the rules themselves add nothing over the concepts. The only lever that
has paid is width, and only three points of it have ever been measured:

    width  64   56,070 parameters   88.91%
    width 128  119,558 parameters   89.15%
    width 256  271,110 parameters   89.76%

This arm re-measures 256 alongside 384 INSIDE ONE HARNESS. The first attempt ran 384 and 512 and got 88.03% and 88.71%, both below the 89.76% on record for
256 - but that 256 point came from the autopilot's adaptive step schedule while this harness uses a fixed one, so the two numbers were not comparable and the
'apples-to-apples' version is the one that matters. A wide model trained at a fixed step for 24 epochs may simply be under-trained, which is a different
finding from 'width does not pay'.

BARS, written before any number exists:
  - at 384 the gain over 256 must be at least +0.20 points for width to still be paying
  - at 512 the gain over 384 must be at least +0.20 points
FALSIFIER: if a doubling of parameters buys less than 0.20 points, width is saturated and the honest public statement is that this architecture and this
28x28 input have a ceiling near 90% - after which accuracy work stops and transparency work is where the remaining value is.

Reports parameter count, wall clock and held-out accuracy per width. Writes /tmp/width_curve.json.
"""
import json
import sys
import time

sys.path.insert(0, '.')
import numpy as np

import glassnet.autopilot as ap
from glassnet.concepts import compute as compute_concepts
from glassnet.concepts import load as load_concepts
from glassnet.data import load as load_fmnist
from glassnet.losses import bce_logits, cross_entropy, l1_sum
from glassnet.optim import SGD
from glassnet.phase2_model import GlassNetPhase2
from glassnet.tensor import Tensor, to_numpy

D = dict(ap.AUTO_PILOT_DEFAULTS)
D.update({'concept_depth': 2, 'num_rules': 30})
DATA_DIR = 'data/fashion'
Xtr, ytr, Xte, yte = load_fmnist(DATA_DIR)
Ctr, Cte, lo, hi = load_concepts(DATA_DIR)
rows = []

for width in (256, 384):
    t0 = time.time()
    rng = np.random.default_rng(0)
    net = GlassNetPhase2(K=D['num_concepts'], R=D['num_rules'], rng=rng,
                         concept_hidden=width, concept_depth=D['concept_depth'])
    opt = SGD(net.parameters(), lr=D['start_learning_rate'], momentum=D['momentum'])
    bpe = len(Xtr) // D['batch_size']
    for ep in range(D['max_epochs']):
        order = rng.permutation(len(Xtr))
        for b in range(bpe):
            i = order[b * D['batch_size']:(b + 1) * D['batch_size']]
            f = net.forward(Tensor(np.asarray(Xtr[i], dtype=np.float32)))
            loss = (cross_entropy(f['logits'], ytr[i])
                    + D['concept_loss_alpha'] * bce_logits(f['concept_pre'], np.asarray(Ctr[i], dtype=np.float32))
                    + D['l1_lambda'] * l1_sum(net.rules.W))
            opt.zero_grad()
            loss.backward()
            opt.step()
        print('  width %d epoch %2d' % (width, ep + 1), flush=True)
    net.prune_rule_connections(keep=D['prune_keep_connections'])
    correct = 0
    for i in range(0, len(Xte), 256):
        lg = to_numpy(net.predict(np.asarray(Xte[i:i + 256], dtype=np.float32))['logits'].data)
        correct += int((lg.argmax(axis=1) == yte[i:i + 256]).sum())
    acc = correct / len(Xte)
    params = int(sum(p.data.size for p in net.parameters()))
    rows.append({'width': width, 'params': params, 'accuracy': acc, 'wall_s': round(time.time() - t0, 1)})
    json.dump(rows, open('/tmp/width_curve.json', 'w'), indent=1)
    print('RESULT width %d: %.2f%% held out, %d parameters, %.0f s' % (width, 100 * acc, params, time.time() - t0), flush=True)

print('reference points: width 64 88.91%, width 128 89.15%, width 256 89.76%')
for r in rows:
    print('RESULT curve width %d params %d accuracy %.2f%% wall %.0f s'
          % (r['width'], r['params'], 100 * r['accuracy'], r['wall_s']), flush=True)
print('OUTCOME width-curve COMPLETE')
