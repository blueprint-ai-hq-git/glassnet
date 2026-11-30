"""GENERALISE VS MEMORISE - measured side by side, which has never been done for this model.

His demand, in his words: it should "learn and understand how it works in a simple way easily and generalisation equally and also memorize easily and
equally, like it knows when it has to do which one". You cannot manage that before you can measure it, and this model has only ever been reported as
one held-out accuracy number, which hides the difference completely.

What is measured, per run:
  SEEN      accuracy on the exact images it was trained on (memorisation, and the honest first number)
  UNSEEN    accuracy on held-out images (generalisation)
  GAP       seen minus unseen: near zero means it is not leaning on memory, large means it is
  SHIFT     held-out accuracy with the image moved by 1 and 2 pixels (generalisation under a change it never saw)
  NOISE     held-out accuracy with gaussian pixel noise (sigma 0.10 and 0.20)

Four data budgets: 100%, 50%, 25% and 12.5% of the training set. That ladder is the actual test of "does it learn or memorise": a learner holds
UNSEEN up as data shrinks and widens GAP slowly, a memoriser collapses on UNSEEN while SEEN stays high.

Everything is the shipped configuration - concepts 14, rules 30, concept head 64 wide and two deep, alpha 1.0, L1 0.005, batch 128, lr 0.1,
momentum 0.90, 24 epochs. Three seeds per budget.

BARS, written before any number exists:
  - GAP must be reported for every budget with its seed spread (no single-seed claims)
  - at the 12.5% budget, UNSEEN must stay above the 10% chance floor by a wide margin and be reported against the 100% budget, not on its own
  - SHIFT at 1 pixel must not fall more than 10 points below UNSEEN; a bigger fall means the model is keyed to exact pixel positions
FALSIFIER: if GAP is large at 100% or UNSEEN collapses at 12.5%, then this model memorises rather than generalises at this size, and the public page
must say that in place of the accuracy headline.

Writes /tmp/genmem_<budget>_s<seed>.json and prints RESULT lines.
"""
import json
import sys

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
D.update({'concept_depth': 2, 'concept_hidden': 64, 'num_rules': 30})
DATA_DIR = 'data/fashion'
Xtr, ytr, Xte, yte = load_fmnist(DATA_DIR)
_, Cte_all, lo, hi = load_concepts(DATA_DIR)


def predict_acc(net, X, y, batch=512):
    correct = 0
    for i in range(0, len(X), batch):
        out = net.predict(np.asarray(X[i:i + batch], dtype=np.float32))
        lg = to_numpy(out['logits'].data)
        correct += int((lg.argmax(axis=1) == np.asarray(y[i:i + batch])).sum())
    return correct / len(X)


def shift(X, k):
    """Move every image right and down by k pixels, filling with zeros. A change the model never trained on."""
    out = np.zeros_like(X)
    img = X.reshape(-1, 28, 28)
    o = out.reshape(-1, 28, 28)
    if k > 0:
        o[:, k:, k:] = img[:, :28 - k, :28 - k]
    else:
        o[:, :28 + k, :28 + k] = img[:, -k:, -k:]
    return out


def noisy(X, sigma, rng):
    return np.clip(X + rng.normal(0.0, sigma, X.shape).astype(np.float32), 0.0, 1.0)


def train_one(frac, seed):
    rng = np.random.default_rng(seed)
    n = int(len(Xtr) * frac)
    idx = rng.permutation(len(Xtr))[:n]
    X, y = Xtr[idx], ytr[idx]
    C, _, _ = compute_concepts(X, lo, hi)
    net = GlassNetPhase2(K=D['num_concepts'], R=D['num_rules'], rng=rng,
                         concept_hidden=D['concept_hidden'], concept_depth=D['concept_depth'])
    opt = SGD(net.parameters(), lr=D['start_learning_rate'], momentum=D['momentum'])
    bpe = max(1, len(X) // D['batch_size'])
    for ep in range(D['max_epochs']):
        order = rng.permutation(len(X))
        for b in range(bpe):
            i = order[b * D['batch_size']:(b + 1) * D['batch_size']]
            xb = Tensor(np.asarray(X[i], dtype=np.float32))
            f = net.forward(xb)
            loss = (cross_entropy(f['logits'], y[i])
                    + D['concept_loss_alpha'] * bce_logits(f['concept_pre'], np.asarray(C[i], dtype=np.float32))
                    + D['l1_lambda'] * l1_sum(net.rules.W))
            opt.zero_grad()
            loss.backward()
            opt.step()
    net.prune_rule_connections(keep=D['prune_keep_connections'])
    return net, X, y


for frac in (1.0, 0.5, 0.25, 0.125):
    for seed in (0, 1, 2):
        net, Xs, ys = train_one(frac, seed)
        rng = np.random.default_rng(1000 + seed)
        seen = predict_acc(net, Xs, ys)
        unseen = predict_acc(net, Xte, yte)
        res = {'frac': frac, 'seed': seed, 'n_train': int(len(Xs)),
               'seen': seen, 'unseen': unseen, 'gap': seen - unseen,
               'shift1': predict_acc(net, shift(Xte, 1), yte),
               'shift2': predict_acc(net, shift(Xte, 2), yte),
               'noise10': predict_acc(net, noisy(Xte, 0.10, rng), yte),
               'noise20': predict_acc(net, noisy(Xte, 0.20, rng), yte)}
        json.dump(res, open('/tmp/genmem_%.3f_s%d.json' % (frac, seed), 'w'), indent=1)
        print('RESULT frac %.3f seed %d n %5d | seen %.2f%% unseen %.2f%% gap %+.2f | shift1 %.2f%% shift2 %.2f%% | noise10 %.2f%% noise20 %.2f%%'
              % (frac, seed, len(Xs), 100 * seen, 100 * unseen, 100 * res['gap'],
                 100 * res['shift1'], 100 * res['shift2'], 100 * res['noise10'], 100 * res['noise20']), flush=True)

print('done')
