"""DOES THE INSIDE OF THE MODEL KNOW MORE THAN ITS CONFIDENCE DOES?

Two results so far say the model cannot tell when it is reciting: at matched confidence it is up to 12.98 points more accurate on images it trained on, and
charging it for confidence with label smoothing only gets that gap to 8.81. Both were measured on the OUTPUT confidence. This arm asks the next question,
and it is the one that decides whether his "it should know which it is doing" is reachable: does the model's INTERNAL state carry a usable signal about
whether a given answer is right, better than its own confidence?

Method: train the shipped model, then fit a small linear probe (our own, by hand) on the concept activations to predict CORRECT versus WRONG. The probe is
fitted on a slice of the TRAINING set and evaluated on the held-out set, and its ranking quality is compared against the model's own confidence on exactly
the same held-out images. AUROC is computed here directly from the ranks - no library, because the point is to know what the number means.

BARS, written before any number exists:
  - confidence AUROC on held-out data is reported as the baseline to beat
  - the probe's AUROC must beat it by at least 0.02 to be called a usable signal
FALSIFIER: if probe AUROC is within 0.02 of confidence, the model has no hidden knowledge of its own reliability, and the honest public statement is that
"knows when it is reciting" needs a mechanism added, not one revealed.

Writes /tmp/selective_s<seed>.json and prints RESULT lines.
"""
import json
import sys

sys.path.insert(0, '.')
import numpy as np

import glassnet.autopilot as ap
from glassnet.api import GlassNet
from glassnet.tensor import to_numpy

D = dict(ap.AUTO_PILOT_DEFAULTS)


def auroc(scores, labels):
    """Rank-based AUROC, computed by hand: the probability a positive outranks a negative."""
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels).astype(bool)
    n_pos, n_neg = int(labels.sum()), int((~labels).sum())
    if n_pos == 0 or n_neg == 0:
        return float('nan')
    order = np.argsort(scores)
    ranks = np.empty(len(scores), dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1)
    # average ranks for ties, so equal scores cannot flatter the result
    uniq, inv, counts = np.unique(scores, return_inverse=True, return_counts=True)
    if (counts > 1).any():
        sums = np.zeros(len(uniq))
        np.add.at(sums, inv, ranks)
        ranks = (sums / counts)[inv]
    return float((ranks[labels].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def concepts_and_conf(net, X, batch=512):
    H, p = [], []
    for i in range(0, len(X), batch):
        out = net.predict(np.asarray(X[i:i + batch], dtype=np.float32))
        H.append(to_numpy(out['concepts'].data))
        lg = to_numpy(out['logits'].data).astype(np.float64)
        lg = lg - lg.max(axis=1, keepdims=True)
        e = np.exp(lg)
        pr = e / e.sum(axis=1, keepdims=True)
        p.append(pr)
    return np.concatenate(H), np.concatenate(p)


for seed in (0, 1):
    m = GlassNet('fashion-mnist', seed=seed, out_dir='/tmp/selective_s%d' % seed)
    m.train(silent=True)
    net = m.model
    from glassnet.data import load as load_fmnist
    Xtr, ytr, Xte, yte = load_fmnist('data/fashion')

    # fit the probe on training images the model has seen, evaluate on held-out images it has not
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(Xtr))[:12000]
    Htr, Ptr = concepts_and_conf(net, Xtr[idx])
    correct_tr = (Ptr.argmax(axis=1) == ytr[idx]).astype(np.float64)

    # a plain logistic probe, weights by hand-rolled gradient descent, in closed form for a linear fit
    A = np.hstack([Htr, np.ones((len(Htr), 1))])
    w = np.zeros(A.shape[1])
    for _ in range(400):
        z = A @ w
        pr = 1.0 / (1.0 + np.exp(-z))
        grad = A.T @ (pr - correct_tr) / len(A) + 1e-3 * w
        w -= 0.5 * grad
    probe_acc_train = float(((A @ w > 0) == (correct_tr > 0.5)).mean())

    Hte, Pte = concepts_and_conf(net, Xte)
    correct_te = (Pte.argmax(axis=1) == yte)
    conf = Pte.max(axis=1)
    Ate = np.hstack([Hte, np.ones((len(Hte), 1))])
    probe_te = Ate @ w

    a_conf = auroc(conf, correct_te)
    a_probe = auroc(probe_te, correct_te)
    res = {'seed': seed, 'accuracy': float(correct_te.mean()),
           'auroc_confidence': a_conf, 'auroc_probe': a_probe,
           'probe_minus_confidence': a_probe - a_conf,
           'probe_fit_accuracy_on_train': probe_acc_train,
           'n_probe_fit': int(len(Htr)), 'n_eval': int(len(Hte)),
           'params': int(sum(p.data.size for p in net.parameters()))}
    json.dump(res, open('/tmp/selective_s%d.json' % seed, 'w'), indent=1)
    print('RESULT selective seed %d: acc %.2f%% | AUROC confidence %.4f | AUROC concept probe %.4f | difference %+.4f | probe fit acc on train %.2f%%'
          % (seed, 100 * res['accuracy'], a_conf, a_probe, a_probe - a_conf, 100 * probe_acc_train), flush=True)

print('OUTCOME selective-arm COMPLETE')
