"""Does it know when it is recalling and when it is generalising?

His demand: the model should memorise and generalise equally and "know which one it has to do". A raw seen-versus-unseen gap cannot answer that, because
the two sets differ in difficulty. The fair question is at MATCHED CONFIDENCE: among predictions the model is equally sure about, is it more often right on
images it trained on than on images it has never seen? If yes, its confidence hides a memory advantage, which is exactly the "does not know which it is
doing" failure.

Method: train the shipped model, then score a sample of TRAINING images and all 10,000 held-out images. Bucket every prediction by its softmax maximum
(0.3-0.4, 0.4-0.5, ... 0.9-1.0) and compare accuracy in the same bucket between the two sets. Report each bucket with its counts, because a bucket with
few images is not evidence.

BARS, written before the run:
  - every bucket with at least 200 images in each set is reported with its accuracy difference
  - the model is called CALIBRATED ACROSS SETS if no bucket differs by more than 2 points
FALSIFIER: if trained-on images are more accurate at matched confidence by more than 2 points in the top bucket, its confidence does not mean the same
thing on the two sets, and "knows which it is doing" is false for this model.
"""
import sys

sys.path.insert(0, '.')
import numpy as np

import glassnet.autopilot as ap
from glassnet.api import GlassNet
from glassnet.tensor import to_numpy

m = GlassNet('fashion-mnist', seed=0, out_dir='/tmp/recall')
m.train(silent=True)
net = m.model
print('shipped model: %.2f%% held out, %d parameters'
      % (100 * m.accuracy(), sum(p.data.size for p in net.parameters())))


def probs(X, batch=512):
    out = []
    for i in range(0, len(X), batch):
        lg = to_numpy(net.predict(np.asarray(X[i:i + batch], dtype=np.float32))['logits'].data).astype(np.float64)
        lg = lg - lg.max(axis=1, keepdims=True)
        e = np.exp(lg)
        out.append(e / e.sum(axis=1, keepdims=True))
    return np.concatenate(out)


# a training sample the model has seen, and the held-out set it has never seen
rng = np.random.default_rng(0)
Xtr_all, ytr_all, Xte, yte = m.info.get('Xtr'), m.info.get('ytr'), m.X_test, m.y_test
from glassnet.data import load as load_fmnist
Xtr_all, ytr_all, Xte, yte = load_fmnist('data/fashion')
idx = rng.permutation(len(Xtr_all))[:10000]
Xseen, yseen = Xtr_all[idx], ytr_all[idx]

ps, pu = probs(Xseen), probs(Xte)
conf_s, pred_s = ps.max(axis=1), ps.argmax(axis=1)
conf_u, pred_u = pu.max(axis=1), pu.argmax(axis=1)

print()
print('%-12s %-18s %-18s %s' % ('confidence', 'trained-on images', 'held-out images', 'difference'))
for lo in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
    hi = lo + 0.1
    bm_s = (conf_s >= lo) & (conf_s < hi)
    bm_u = (conf_u >= lo) & (conf_u < hi)
    ns, nu = int(bm_s.sum()), int(bm_u.sum())
    if ns < 200 or nu < 200:
        print('%-12s skipped: %d seen, %d held out (too few to be evidence)' % ('%.1f-%.1f' % (lo, hi), ns, nu))
        continue
    acc_s = float((pred_s[bm_s] == yseen[bm_s]).mean())
    acc_u = float((pred_u[bm_u] == yte[bm_u]).mean())
    print('%-12s %6.2f%% of %-6d %6.2f%% of %-6d %+.2f points'
          % ('%.1f-%.1f' % (lo, hi), 100 * acc_s, ns, 100 * acc_u, nu, 100 * (acc_s - acc_u)))
print()
print('OUTCOME recall-vs-generalise COMPLETE')
