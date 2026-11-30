"""THE PRE-REGISTERED NUMBER: does a firing penalty make wires selective?

The selectivity arm trained fine, but it reported a repair delta computed with min_sel=0.0, which just cuts the eight biggest wrong votes - the
instrument that already failed. The bar written before the run was about the selectivity DISTRIBUTION: at least 10% of rule->class wires at
selectivity 0.60 or above. That number was never printed, so this script prints it, for the shipped configuration and for the firing penalty.

Selectivity of a wire (rule r -> class c) is measured on held-out images:
    bad  = sum of its positive votes on images the model gets WRONG
    good = sum of its positive votes on images the model gets RIGHT
    selectivity = bad / (bad + good)
A wire that only acts when the answer is wrong has selectivity near 1 and can be cut without collateral damage. Today the shipped model has zero
wires above 0.40, which is why surgery failed.
"""
import sys

sys.path.insert(0, '.')
import numpy as np

import glassnet.autopilot as ap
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
Ctr, Cte, lo, hi = load_concepts(DATA_DIR)


def mean_of(t):
    from glassnet.tensor import matmul
    ones = Tensor(np.ones((t.data.shape[1], 1), dtype=np.float32))
    cm = matmul(t, ones) * (1.0 / float(t.data.shape[0]))
    return matmul(Tensor(np.ones((1, cm.data.shape[0]), dtype=np.float32)), cm)


def train_one(sel_penalty, seed):
    rng = np.random.default_rng(seed)
    net = GlassNetPhase2(K=D['num_concepts'], R=D['num_rules'], rng=rng,
                         concept_hidden=D['concept_hidden'], concept_depth=D['concept_depth'])
    opt = SGD(net.parameters(), lr=D['start_learning_rate'], momentum=D['momentum'])
    bpe = len(Xtr) // D['batch_size']
    for ep in range(D['max_epochs']):
        order = rng.permutation(len(Xtr))
        for b in range(bpe):
            idx = order[b * D['batch_size']:(b + 1) * D['batch_size']]
            xb = Tensor(np.asarray(Xtr[idx], dtype=np.float32))
            f = net.forward(xb)
            loss = (cross_entropy(f['logits'], ytr[idx])
                    + D['concept_loss_alpha'] * bce_logits(f['concept_pre'], np.asarray(Ctr[idx], dtype=np.float32))
                    + D['l1_lambda'] * l1_sum(net.rules.W))
            if sel_penalty:
                loss = loss + sel_penalty * mean_of(f['rules'])
            opt.zero_grad()
            loss.backward()
            opt.step()
    net.prune_rule_connections(keep=D['prune_keep_connections'])
    return net


def selectivity(net):
    W = np.asarray(to_numpy(net.answer.W.data), dtype=np.float64)
    bad = np.zeros_like(W)
    good = np.zeros_like(W)
    correct = 0
    for i in range(0, len(Xte), 512):
        out = net.predict(np.asarray(Xte[i:i + 512], dtype=np.float32))
        R = to_numpy(out['rules'].data)
        p = to_numpy(out['logits'].data).argmax(axis=1)
        t = yte[i:i + 512]
        ok = (p == t)
        correct += int(ok.sum())
        for j in range(len(R)):
            if ok[j]:
                good[:, p[j]] += R[j] * W[:, p[j]]
            else:
                bad[:, p[j]] += R[j] * W[:, p[j]]
    bad = np.clip(bad, 0, None)
    good = np.clip(good, 0, None)
    sel = bad / (bad + good + 1e-12)
    return sel, correct / len(Xte)


print('accuracy and SELECTIVITY DISTRIBUTION (the bar was: at least 10% of wires at 0.60 or above)')
print('%-10s %-6s %-9s %-12s %-12s %s' % ('penalty', 'seed', 'accuracy', 'wires>=0.60', 'wires>=0.40', 'max selectivity'))
for pen in (0.0, 0.05):
    for seed in (0, 1):
        net = train_one(pen, seed)
        sel, acc = selectivity(net)
        print('%-10.2f %-6d %-9.2f%% %-12s %-12s %.3f'
              % (pen, seed, 100 * acc,
                 '%d (%.1f%%)' % (int((sel >= 0.60).sum()), 100 * (sel >= 0.60).mean()),
                 '%d (%.1f%%)' % (int((sel >= 0.40).sum()), 100 * (sel >= 0.40).mean()),
                 float(sel.max())), flush=True)
print('done')
