"""ARE THE SHIRT/PULLOVER/COAT/T-SHIRT MISTAKES FIXABLE, OR A COIN FLIP?

Measured this afternoon: the six non-garment classes sit at 95.47% while the four upper-body garments sit at 78.23%, and the top ten confusion pairs
carry 68.7% of all error. Two opposite worlds explain that, and they call for opposite next moves:

  A. SYSTEMATIC: the same images go wrong every time because the model is keyed to one feature and there is a better rule available. Then a targeted
     fix (a better concept, a different split, more data on that family) buys real accuracy.
  B. COIN FLIP: the labels are the problem - a shirt and a T-shirt and a thin pullover differ by fabric and cut, which 28x28 grey pixels barely carry -
     so the same image goes wrong for a different reason each time and no model can fix it.

Two measurements separate them, and neither needs human relabelling:
  1. STABILITY. Train three seeds on the same data. If the SAME images are wrong in all three, the error is a property of the image, not of the seed.
     Measured as the Jaccard overlap of the error sets on the four classes.
  2. NEAREST NEIGHBOUR. For each error, is there a TRAINING image of the class it named that is closer in pixels than any training image of the class it
     should have named? If yes, the label is not recoverable from pixels at this resolution - that item is a ceiling, not a mistake.

BARS, written before any number exists:
  - stability: Jaccard at or above 0.60 across all three seed pairs means SYSTEMATIC (fixable)
  - ambiguity: if 70% or more of the errors have a nearer training neighbour of the wrong class, the family is a ceiling
FALSIFIER for the plan: if Jaccard is below 0.40 and ambiguity is above 70%, then accuracy work on these four classes is not available at this input
resolution, and the honest move is to report 88.9% as near the ceiling for this architecture and pivot to the parts of the system that are still open.

Writes /tmp/ambiguity.json and prints RESULT lines.
"""
import json
import sys

sys.path.insert(0, '.')
import numpy as np

import glassnet.autopilot as ap
from glassnet.api import GlassNet
from glassnet.tensor import to_numpy

FOUR = [0, 2, 4, 6]          # T-shirt/top, Pullover, Coat, Shirt
NAMES = {0: 'T-shirt/top', 2: 'Pullover', 4: 'Coat', 6: 'Shirt'}
DATA_DIR = 'data/fashion'
from glassnet.data import load as load_fmnist

Xtr, ytr, Xte, yte = load_fmnist(DATA_DIR)

errs = {}
preds = {}
for seed in (0, 1, 2):
    m = GlassNet('fashion-mnist', seed=seed, out_dir='/tmp/ambig_s%d' % seed)
    m.train(silent=True)
    net = m.model
    p = []
    for i in range(0, len(Xte), 512):
        lg = to_numpy(net.predict(np.asarray(Xte[i:i + 512], dtype=np.float32))['logits'].data)
        p.extend(lg.argmax(axis=1).tolist())
    p = np.asarray(p)
    preds[seed] = p
    mask = np.isin(yte, FOUR)
    wrong = np.where(mask & (p != yte))[0]
    errs[seed] = set(wrong.tolist())
    acc4 = float((p[mask] == yte[mask]).mean())
    acc_rest = float((p[~mask] == yte[~mask]).mean())
    print('RESULT stability seed %d: four-family accuracy %.2f%%, other six %.2f%%, %d errors in the family'
          % (seed, 100 * acc4, 100 * acc_rest, len(wrong)), flush=True)

jac = []
for a, b in ((0, 1), (0, 2), (1, 2)):
    inter = len(errs[a] & errs[b])
    union = len(errs[a] | errs[b])
    j = inter / max(union, 1)
    jac.append(j)
    print('RESULT overlap seeds %d vs %d: %d shared of %d union -> Jaccard %.3f' % (a, b, inter, union, j), flush=True)

# nearest-neighbour ambiguity: on seed 0's family errors, compare pixel distance to the true class against the named class
sub = sorted(errs[0])[:400]
Xsub = Xte[sub]
cand = np.isin(ytr, FOUR)
Xc = Xtr[cand].reshape(-1, 784).astype(np.float32)
yc = ytr[cand]
Xs = Xsub.reshape(-1, 784).astype(np.float32)
d2 = (Xs ** 2).sum(1)[:, None] + (Xc ** 2).sum(1)[None, :] - 2 * (Xs @ Xc.T)
d2 = np.clip(d2, 0, None)
nearer_wrong, out_of_family, counted = 0, 0, 0
for row, idx in enumerate(sub):
    t, p_ = int(yte[idx]), int(preds[0][idx])
    # A CRASH HERE IS A RESULT TO SHAPE, NOT A BUG TO HIDE: some family errors are read as a class OUTSIDE the family (a coat read as a dress),
    # so there is no wrong-class candidate inside the four to compare against. Those are counted separately instead of being fed to .min() on an
    # empty array, which is what crashed the first run after printing its stability numbers.
    if p_ not in FOUR:
        out_of_family += 1
        continue
    dt = d2[row][yc == t]
    dp = d2[row][yc == p_]
    if dt.size == 0 or dp.size == 0:
        continue
    counted += 1
    if dp.min() < dt.min():
        nearer_wrong += 1
amb = nearer_wrong / max(counted, 1)
print('RESULT out-of-family reads among these errors: %d of %d (%.1f%%) - excluded from the neighbour test, not hidden'
      % (out_of_family, len(sub), 100 * out_of_family / max(len(sub), 1)))
print('RESULT ambiguity: %d of %d comparable family errors (%.1f%%) have a CLOSER training image of the class they named than of the true class'
      % (nearer_wrong, counted, 100 * amb), flush=True)

mean_jac = float(np.mean(jac))
out = {'jaccard': jac, 'mean_jaccard': mean_jac, 'ambiguity_rate': amb,
       'n_sampled_errors': len(sub), 'n_counted_neighbour': counted, 'n_out_of_family': out_of_family,
       'family_errors_seed0': len(errs[0])}
json.dump(out, open('/tmp/ambiguity.json', 'w'), indent=1)
print('RESULT verdict: mean Jaccard %.3f (bar 0.60 for systematic) and ambiguity %.1f%% (bar 70%% for ceiling)' % (mean_jac, 100 * amb))
print('OUTCOME ambiguity COMPLETE')
