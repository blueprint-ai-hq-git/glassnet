"""ANSWER-LAYER ARM - a wire whose strength depends on the image.

The measured problem, from two failed arms: one weight serves all 10,000 images, so every wire's votes are a mix of right and wrong, and no wire can
be cut without taking correct answers with it. Measured selectivity: 0 of 300 wires above 0.60 in the shipped model, and making rules fire ten times
rarer did not change that (0 of 300 either way). So the next lever is the answer layer itself.

The change, and the only change: each rule's vote is scaled by a per-image gate

    g = sigmoid(h @ G + b_g)            g: (images, rules)
    logits = ((r * g) @ W_answer) + b   instead of (r @ W_answer) + b

so rule r can vote for a class only on the images where its gate is open. If the gate learns to be open where the rule is right and shut where it is
wrong, the wire becomes selective, and selective means repairable. Everything else is the shipped configuration: concepts 14, rule hidden 30,
concept head hidden 64 with two layers, alpha 1.0, L1 0.005, batch 128, lr 0.1, momentum 0.90, 24 epochs, prune to top-3.

BARS, written before any number exists (queue item 1b):
  - at least 10% of rule->class wires at selectivity >= 0.60 (shipped model: 0 of 300)
  - held-out accuracy not below 86.0% (a real drop is allowed; this is a structural change)
  - cutting the 8 most selective wires IMPROVES held-out accuracy, against a matched random-wire control
FALSIFIER: if selectivity or accuracy misses, this lever is dead too, and the public sentence becomes "surgical repair is not available at this size".

Three seeds. Writes /tmp/gate_s<seed>.json and prints RESULT lines.
"""
import json
import sys

sys.path.insert(0, '.')
import numpy as np

import glassnet.autopilot as ap
from glassnet.concepts import load as load_concepts
from glassnet.data import load as load_fmnist
from glassnet.layers import Dense
from glassnet.losses import bce_logits, cross_entropy, l1_sum
from glassnet.optim import SGD
from glassnet.tensor import Tensor, matmul, mul, relu, sigmoid, to_numpy

D = dict(ap.AUTO_PILOT_DEFAULTS)
D.update({'concept_depth': 2, 'concept_hidden': 64, 'num_rules': 30})
DATA_DIR = 'data/fashion'
Xtr, ytr, Xte, yte = load_fmnist(DATA_DIR)
Ctr, Cte, lo, hi = load_concepts(DATA_DIR)


class GatedNet:
    """Same architecture as shipped, plus a per-image gate on each rule's vote (the one new thing)."""

    def __init__(self, K=14, R=30, hidden=64, depth=2, classes=10, rng=None):
        rng = rng if rng is not None else np.random.default_rng()
        self.K, self.R = K, R
        self.gates = [Dense(784, hidden, rng=rng, name='gate_in')]
        for d in range(1, depth):
            self.gates.append(Dense(hidden, hidden, rng=rng, name='gate%d' % (d + 1)))
        self.concept = Dense(hidden, K, rng=rng, name='concept')
        self.rules = Dense(K, R, rng=rng, name='rules')
        self.gate = Dense(K, R, rng=rng, name='rulegate')
        self.gate.b.data[:] = 1.0                      # start mostly open, so training begins near the shipped model
        self.answer = Dense(R, classes, rng=rng, name='answer')

    def forward(self, x):
        g = relu(self.gates[0](x))
        for extra in self.gates[1:]:
            g = relu(extra(g))
        z_c = self.concept(g)
        h = sigmoid(z_c)
        r = sigmoid(self.rules(h))
        gate = sigmoid(self.gate(h))                   # (N, R) per-image, per-rule
        r_eff = mul(r, gate)
        logits = self.answer(r_eff)
        return {'logits': logits, 'concepts': h, 'concept_pre': z_c, 'rules': r, 'gate': gate, 'rules_eff': r_eff}

    def parameters(self):
        ps = []
        for g in self.gates:
            ps += g.parameters()
        ps += self.concept.parameters() + self.rules.parameters() + self.gate.parameters() + self.answer.parameters()
        return ps

    def predict(self, x):
        return self.forward(Tensor(x))

    def prune(self, keep=3):
        W = self.rules.W.data
        for r in range(W.shape[1]):
            idx = np.argsort(np.abs(W[:, r]))[::-1][:keep]
            vals = W[idx, r].copy()
            W[:, r] = 0.0
            W[idx, r] = vals


def mean_of(t):
    ones = Tensor(np.ones((t.data.shape[1], 1), dtype=np.float32))
    cm = matmul(t, ones) * (1.0 / float(t.data.shape[0]))
    return matmul(Tensor(np.ones((1, cm.data.shape[0]), dtype=np.float32)), cm)


def evaluate(net, X, y, batch=512):
    """Accuracy plus the per-wire selectivity, measured with the gated contributions."""
    W = np.asarray(to_numpy(net.answer.W.data), dtype=np.float64)
    bad = np.zeros_like(W)
    good = np.zeros_like(W)
    correct = 0
    for i in range(0, len(X), batch):
        out = net.predict(np.asarray(X[i:i + batch], dtype=np.float32))
        g = to_numpy(out['gate'].data)
        r = to_numpy(out['rules'].data)
        eff = g * r
        p = to_numpy(out['logits'].data).argmax(axis=1)
        t = np.asarray(y[i:i + batch])
        correct += int((p == t).sum())
        for j in range(len(eff)):
            if p[j] == t[j]:
                good[:, p[j]] += eff[j] * W[:, p[j]]
            else:
                bad[:, p[j]] += eff[j] * W[:, p[j]]
    bad = np.clip(bad, 0, None)
    good = np.clip(good, 0, None)
    sel = bad / (bad + good + 1e-12)
    return correct / len(X), sel, W


def cut_test(net, sel, W, X, y, n_cuts=8, seed=1, batch=512):
    """Cut the most selective wires and compare with cutting random wires matched on |weight|."""
    rng = np.random.default_rng(seed)
    idx = np.dstack(np.unravel_index(np.argsort(-sel, axis=None), sel.shape))[0][:n_cuts]
    W0 = np.array(W, copy=True)
    base = evaluate(net, X, y)[0]
    for r, c in idx:
        net.answer.W.data[int(r), int(c)] = 0.0
    cut_acc = evaluate(net, X, y)[0]
    net.answer.W.data[:] = W0.astype(np.float32)
    rand = []
    for r, c in idx:
        size = abs(W0[r, c])
        band = np.argwhere(np.abs(np.abs(W0) - size) <= 0.5 * max(size, 1e-6))
        rand.append(tuple(band[int(rng.integers(len(band)))]) if len(band) else (int(rng.integers(W0.shape[0])), int(rng.integers(W0.shape[1]))))
    for r, c in rand:
        net.answer.W.data[int(r), int(c)] = 0.0
    ctl_acc = evaluate(net, X, y)[0]
    net.answer.W.data[:] = W0.astype(np.float32)
    return base, cut_acc, ctl_acc


def train_one(seed):
    rng = np.random.default_rng(seed)
    net = GatedNet(K=D['num_concepts'], R=D['num_rules'], hidden=D['concept_hidden'],
                   depth=D['concept_depth'], rng=rng)
    opt = SGD(net.parameters(), lr=D['start_learning_rate'], momentum=D['momentum'])
    bpe = len(Xtr) // D['batch_size']
    for ep in range(D['max_epochs']):
        order = rng.permutation(len(Xtr))
        for b in range(bpe):
            i = order[b * D['batch_size']:(b + 1) * D['batch_size']]
            xb = Tensor(np.asarray(Xtr[i], dtype=np.float32))
            f = net.forward(xb)
            loss = (cross_entropy(f['logits'], ytr[i])
                    + D['concept_loss_alpha'] * bce_logits(f['concept_pre'], np.asarray(Ctr[i], dtype=np.float32))
                    + D['l1_lambda'] * l1_sum(net.rules.W))
            opt.zero_grad()
            loss.backward()
            opt.step()
        if ep in (0, 7, 15, 23):
            print('  seed %d epoch %2d test %.2f%%' % (seed, ep + 1, 100 * evaluate(net, Xte, yte)[0]), flush=True)
    net.prune(keep=3)
    return net


for seed in (0, 1, 2):
    net = train_one(seed)
    acc, sel, W = evaluate(net, Xte, yte)
    n60 = int((sel >= 0.60).sum())
    n40 = int((sel >= 0.40).sum())
    base, cut_acc, ctl_acc = cut_test(net, sel, W, Xte, yte)
    out = {'seed': seed, 'accuracy': acc, 'wires_ge_060': n60, 'wires_ge_040': n40,
           'max_selectivity': float(sel.max()), 'n_wires': int(sel.size),
           'share_ge_060': n60 / float(sel.size), 'base': base,
           'after_cut': cut_acc, 'after_control': ctl_acc,
           'repair_delta': cut_acc - base, 'control_delta': ctl_acc - base,
           'params': int(sum(p.data.size for p in net.parameters()))}
    json.dump(out, open('/tmp/gate_s%d.json' % seed, 'w'), indent=1)
    print('RESULT gate seed %d: acc %.2f%% wires>=0.60 %d of %d (%.1f%%) wires>=0.40 %d max_sel %.3f | cut repair %+.2f control %+.2f | params %d'
          % (seed, 100 * acc, n60, sel.size, 100 * n60 / sel.size, n40, sel.max(),
             100 * (cut_acc - base), 100 * (ctl_acc - base), out['params']), flush=True)

print('done')
