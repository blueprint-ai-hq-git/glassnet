"""HONESTY HEAD - can the model be TAUGHT to know when it is guessing?

Measured fact this afternoon: the shipped model cannot tell when it is reciting. At matched confidence it is up to 12.98 points more accurate on images it
trained on, label smoothing only gets that to 8.81, and its own internal concept layer carries LESS information about reliability (AUROC 0.726) than its
plain confidence does (0.897). So the signal is not sitting inside this model waiting to be found. The only remaining honest option is to train one.

THE PROTOCOL, and the reason it is built this way
The trap that ruined the first probe: fitting on training images and testing on unseen ones, which measures the change of distribution rather than a
usable signal. So this arm carves the data three ways:

    classifier training   90% of the training set   - the only images the classifier's gradients ever touch
    head training         10% of the training set   - images the CLASSIFIER never saw, so the head is taught the deployment condition
    evaluation            the 10,000 held-out images

The head is a small network written here, from scratch, on the model's own named concept activations (14 numbers) plus its rule activations (30 numbers):
41 inputs -> 16 hidden (relu) -> 1 logit, trained with BCE to predict CORRECT versus WRONG. It gets no access to the logits or the label, because the
question is whether the model's internal state can be turned into a reliability signal, not whether its output can be rescaled.

BARS, written before any number exists:
  - the head's AUROC on held-out images must beat the model's own confidence AUROC by at least 0.02 to be called a usable mechanism
  - if it beats it, the gap at matched confidence must also be reported for the combined signal (confidence and head together)
FALSIFIER: if the head lands within 0.02 of confidence, then a trained-from-scratch head on the same state does not recover the signal either, and the
honest public statement is that this architecture cannot support knowing-when-it-recites without changing the architecture itself.

Writes /tmp/honesty_s<seed>.json and prints RESULT lines.
"""
import json
import sys

sys.path.insert(0, '.')
import numpy as np

import glassnet.autopilot as ap
from glassnet.concepts import compute as compute_concepts
from glassnet.data import load as load_fmnist
from glassnet.losses import bce_logits, cross_entropy, l1_sum
from glassnet.optim import SGD
from glassnet.phase2_model import GlassNetPhase2
from glassnet.tensor import Tensor, matmul, relu, sigmoid, to_numpy

D = dict(ap.AUTO_PILOT_DEFAULTS)
D.update({'concept_depth': 2, 'concept_hidden': 64, 'num_rules': 30})
Xtr_all, ytr_all, Xte, yte = load_fmnist('data/fashion')
K, R, HID, CLASSES = 14, 30, 16, 10


def auroc(scores, labels):
    s = np.asarray(scores, dtype=np.float64)
    l = np.asarray(labels).astype(bool)
    n_pos, n_neg = int(l.sum()), int((~l).sum())
    if n_pos == 0 or n_neg == 0:
        return float('nan')
    order = np.argsort(s)
    ranks = np.empty(len(s))
    ranks[order] = np.arange(1, len(s) + 1)
    uniq, inv, counts = np.unique(s, return_inverse=True, return_counts=True)
    if (counts > 1).any():
        sums = np.zeros(len(uniq))
        np.add.at(sums, inv, ranks)
        ranks = (sums / counts)[inv]
    return float((ranks[l].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


class Head:
    """One hidden layer over the model's own state, trained by hand: forward, backward, plain SGD."""

    def __init__(self, n_in=K + R, hidden=HID, rng=None):
        rng = rng or np.random.default_rng(0)
        self.W1 = (rng.standard_normal((n_in, hidden)) * np.sqrt(2.0 / n_in)).astype(np.float64)
        self.b1 = np.zeros(hidden)
        self.W2 = (rng.standard_normal((hidden, 1)) * np.sqrt(1.0 / hidden)).astype(np.float64)
        self.b2 = np.zeros(1)

    def forward(self, X):
        z1 = X @ self.W1 + self.b1
        a1 = np.maximum(z1, 0)
        z2 = a1 @ self.W2 + self.b2
        return z1, a1, z2.ravel()

    def fit(self, X, y, epochs=400, lr=0.05):
        for _ in range(epochs):
            z1, a1, z2 = self.forward(X)
            p = 1.0 / (1.0 + np.exp(-z2))
            dz2 = (p - y)[:, None] / len(X)
            gW2 = a1.T @ dz2
            gb2 = dz2.sum(axis=0)
            da1 = dz2 @ self.W2.T
            dz1 = da1 * (z1 > 0)
            gW1 = X.T @ dz1
            gb1 = dz1.sum(axis=0)
            self.W1 -= lr * gW1
            self.b1 -= lr * gb1
            self.W2 -= lr * gW2
            self.b2 -= lr * gb2
        return self

    def score(self, X):
        return self.forward(X)[2]


def state_of(net, X, batch=512):
    H, Rr = [], []
    for i in range(0, len(X), batch):
        out = net.predict(np.asarray(X[i:i + batch], dtype=np.float32))
        H.append(to_numpy(out['concepts'].data))
        Rr.append(to_numpy(out['rules'].data))
    return np.concatenate(H).astype(np.float64), np.concatenate(Rr).astype(np.float64)


def probs_of(net, X, batch=512):
    out = []
    for i in range(0, len(X), batch):
        lg = to_numpy(net.predict(np.asarray(X[i:i + batch], dtype=np.float32))['logits'].data).astype(np.float64)
        lg = lg - lg.max(axis=1, keepdims=True)
        e = np.exp(lg)
        out.append(e / e.sum(axis=1, keepdims=True))
    return np.concatenate(out)


for seed in (0, 1, 2):
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(Xtr_all))
    n_head = int(0.10 * len(order))
    head_idx = order[:n_head]              # never shown to the classifier
    fit_idx = order[n_head:]
    Xf, yf = Xtr_all[fit_idx], ytr_all[fit_idx]
    Cf, _, _ = compute_concepts(Xf, None, None)

    net = GlassNetPhase2(K=K, R=R, rng=rng, concept_hidden=D['concept_hidden'], concept_depth=D['concept_depth'])
    opt = SGD(net.parameters(), lr=D['start_learning_rate'], momentum=D['momentum'])
    bpe = len(Xf) // D['batch_size']
    for ep in range(D['max_epochs']):
        perm = rng.permutation(len(Xf))
        for b in range(bpe):
            i = perm[b * D['batch_size']:(b + 1) * D['batch_size']]
            f = net.forward(Tensor(np.asarray(Xf[i], dtype=np.float32)))
            loss = (cross_entropy(f['logits'], yf[i])
                    + D['concept_loss_alpha'] * bce_logits(f['concept_pre'], np.asarray(Cf[i], dtype=np.float32))
                    + D['l1_lambda'] * l1_sum(net.rules.W))
            opt.zero_grad()
            loss.backward()
            opt.step()
    net.prune_rule_connections(keep=D['prune_keep_connections'])

    # the head is taught on images the classifier never trained on, which is the deployment condition
    Xh, yh = Xtr_all[head_idx], ytr_all[head_idx]
    Hh, Rh = state_of(net, Xh)
    Ph = probs_of(net, Xh)
    correct_h = (Ph.argmax(axis=1) == yh).astype(np.float64)
    head = Head(rng=rng).fit(np.hstack([Hh, Rh]), correct_h)

    Ht, Rt = state_of(net, Xte)
    Pt = probs_of(net, Xte)
    correct_t = (Pt.argmax(axis=1) == yte)
    conf = Pt.max(axis=1)
    head_s = head.score(np.hstack([Ht, Rt]))

    a_conf = auroc(conf, correct_t)
    a_head = auroc(head_s, correct_t)
    # combined: confidence rank plus head rank, since the two may fail on different images
    combined = auroc(0.5 * (conf.argsort().argsort() + head_s.argsort().argsort()), correct_t)
    res = {'seed': seed, 'accuracy': float(correct_t.mean()),
           'auroc_confidence': a_conf, 'auroc_head': a_head, 'auroc_combined': combined,
           'head_minus_confidence': a_head - a_conf,
           'head_train_correct_rate': float(correct_h.mean()),
           'n_fit': int(len(Xf)), 'n_head': int(len(Xh)), 'n_eval': int(len(Xte))}
    json.dump(res, open('/tmp/honesty_s%d.json' % seed, 'w'), indent=1)
    print('RESULT honesty seed %d: acc %.2f%% | AUROC confidence %.4f | head %.4f | combined %.4f | head-confidence %+.4f | head trained on %d images the classifier never saw (its own error rate there %.1f%%)'
          % (seed, 100 * res['accuracy'], a_conf, a_head, combined, a_head - a_conf,
             len(Xh), 100 * (1 - res['head_train_correct_rate'])), flush=True)

print('OUTCOME honesty-head-arm COMPLETE')
