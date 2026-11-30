"""DOES THE INSIDE OF THE MODEL KNOW MORE THAN ITS CONFIDENCE DOES? - held-out-fitted version.

Two results so far say the model cannot tell when it is reciting: at matched confidence it is up to 12.98 points more accurate on images it trained on, and
charging it for confidence with label smoothing only gets that gap to 8.81. Both were measured on the OUTPUT confidence. This arm asks the next question,
and it is the one that decides whether his "it should know which it is doing" is reachable: does the model's INTERNAL state carry a usable signal about
whether a given answer is right, better than its own confidence?

WHY THIS SECOND VERSION EXISTS: the first fitted the probe on training images, where the model is 92% right, and applied it to held-out images - so its
weakness (AUROC 0.7085 against confidence's 0.8972) could be a change of distribution rather than a missing signal. This version removes that objection:
the probe is fitted INSIDE the held-out set, two-fold, so fit and evaluation come from the same distribution and nothing is excused by the shift.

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


for seed in (0, 1, 2):
    m = GlassNet('fashion-mnist', seed=seed, out_dir='/tmp/selective_s%d' % seed)
    m.train(silent=True)
    net = m.model
    from glassnet.data import load as load_fmnist
    Xtr, ytr, Xte, yte = load_fmnist('data/fashion')

    # two-fold inside the held-out set: fit on half, evaluate on the other half, then swap
    rng = np.random.default_rng(seed)
    Hte_all, Pte_all = concepts_and_conf(net, Xte)
    correct_all = (Pte_all.argmax(axis=1) == yte).astype(np.float64)
    perm = rng.permutation(len(Xte))
    halves = [perm[:len(perm) // 2], perm[len(perm) // 2:]]

    def fit_probe(Hf, cf):
        A = np.hstack([Hf, np.ones((len(Hf), 1))])
        w = np.zeros(A.shape[1])
        for _ in range(400):
            pr = 1.0 / (1.0 + np.exp(-(A @ w)))
            w -= 0.5 * (A.T @ (pr - cf) / len(A) + 1e-3 * w)
        return w

    a_conf, a_probe, fits = [], [], []
    for a_i, b_i in ((0, 1), (1, 0)):
        w = fit_probe(Hte_all[halves[a_i]], correct_all[halves[a_i]])
        Ah = np.hstack([Hte_all[halves[b_i]], np.ones((len(halves[b_i]), 1))])
        a_probe.append(auroc(Ah @ w, correct_all[halves[b_i]].astype(bool)))
        a_conf.append(auroc(Pte_all[halves[b_i]].max(axis=1), correct_all[halves[b_i]].astype(bool)))
        fits.append(float(((Ah @ w > 0) == (correct_all[halves[b_i]] > 0.5)).mean()))
    probe_acc_train = float(np.mean(fits))
    a_conf, a_probe = float(np.mean(a_conf)), float(np.mean(a_probe))
    res = {'seed': seed, 'accuracy': float(correct_all.mean()),
           'auroc_confidence': a_conf, 'auroc_probe': a_probe,
           'probe_minus_confidence': a_probe - a_conf,
           'probe_fit_accuracy_on_train': probe_acc_train,
           'n_probe_fit': int(len(halves[0])), 'n_eval': int(len(halves[1])),
           'params': int(sum(p.data.size for p in net.parameters()))}
    json.dump(res, open('/tmp/selectivecv_s%d.json' % seed, 'w'), indent=1)
    print('RESULT selectivecv seed %d: acc %.2f%% | AUROC confidence %.4f | AUROC concept probe %.4f | difference %+.4f | probe fit acc on its own half %.2f%%'
          % (seed, 100 * res['accuracy'], a_conf, a_probe, a_probe - a_conf, 100 * probe_acc_train), flush=True)

print('OUTCOME selective-cv-arm COMPLETE')
