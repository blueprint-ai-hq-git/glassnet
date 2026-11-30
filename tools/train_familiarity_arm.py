"""FAMILIARITY ARM - can the matched-confidence gap be closed?

Measured last hour (tools/check_recall_vs_generalise.py): at matched confidence the shipped model is consistently more accurate on images it trained on
than on images it has never seen - +12.98 points in the 0.4-0.5 band, +9.81 at 0.7-0.8, +6.53 at 0.8-0.9, and only +1.45 where it is certain. The bar
was that no bucket may differ by more than 2 points, so five of six buckets failed: its confidence does not mean the same thing on new images.

The hypothesis this tests: the gap exists because the model is allowed to become very confident on familiar images without being asked to justify that
confidence. Label smoothing charges it for exactly that - every training label is spread a little across the other classes - so a memorised image cannot
earn 0.99 confidence for free.

The one change: cross-entropy against smoothed targets (epsilon 0.10) instead of integer labels. Everything else is the shipped configuration.

BARS, written before any number exists:
  - the worst matched-confidence bucket gap must fall from 12.98 points to at most 5 points
  - every bucket with at least 200 images per set must be within 5 points (the old bar of 2 was missed everywhere; 5 is the honest next step)
  - held-out accuracy must not fall below 86.5% (shipped: 88.91%)
FALSIFIER: if smoothing lowers confidence but the matched-confidence gap stays above 5 points, then the gap is not a confidence problem and the next
lever is a per-image familiarity term the model cannot launder - and the public page keeps the honest statement that it does not know when it recalls.

Writes /tmp/fam_s<seed>.json and prints RESULT lines.
"""
import json
import sys

sys.path.insert(0, '.')
import numpy as np

import glassnet.autopilot as ap
from glassnet.data import load as load_fmnist
from glassnet.concepts import compute as compute_concepts
from glassnet.concepts import load as load_concepts
from glassnet.losses import bce_logits, l1_sum
from glassnet.optim import SGD
from glassnet.phase2_model import GlassNetPhase2
from glassnet.tensor import Tensor, to_numpy

D = dict(ap.AUTO_PILOT_DEFAULTS)
D.update({'concept_depth': 2, 'concept_hidden': 64, 'num_rules': 30})
DATA_DIR = 'data/fashion'
Xtr, ytr, Xte, yte = load_fmnist(DATA_DIR)
Ctr, Cte, lo, hi = load_concepts(DATA_DIR)
EPS = 0.10
CLASSES = 10


def soft_ce(logits, y, eps=EPS):
    """Cross-entropy against smoothed targets, written here because it must carry gradients through our own engine."""
    N = logits.data.shape[0]
    z = logits.data - logits.data.max(axis=1, keepdims=True)
    e = np.exp(z)
    p = e / e.sum(axis=1, keepdims=True)
    t = np.full((N, CLASSES), eps / CLASSES, dtype=logits.data.dtype)
    t[np.arange(N), y] += 1.0 - eps
    loss_val = float(-(t * np.log(np.clip(p, 1e-12, None))).sum(axis=1).mean())
    out = Tensor(loss_val, requires_grad=logits.requires_grad, _prev=(logits,))

    def bw():
        if out.grad is None:
            return
        g = out.grad * ((p - t) / N)
        if logits.grad is None:
            logits.grad = g
        else:
            logits.grad = logits.grad + g
    out._backward = bw
    return out


def predict_acc(net, X, y, batch=512):
    correct = 0
    for i in range(0, len(X), batch):
        lg = to_numpy(net.predict(np.asarray(X[i:i + batch], dtype=np.float32))['logits'].data)
        correct += int((lg.argmax(axis=1) == np.asarray(y[i:i + batch])).sum())
    return correct / len(X)


def probs(net, X, batch=512):
    out = []
    for i in range(0, len(X), batch):
        lg = to_numpy(net.predict(np.asarray(X[i:i + batch], dtype=np.float32))['logits'].data).astype(np.float64)
        lg = lg - lg.max(axis=1, keepdims=True)
        e = np.exp(lg)
        out.append(e / e.sum(axis=1, keepdims=True))
    return np.concatenate(out)


def matched_confidence(net, Xseen, yseen, Xun, yun):
    ps, pu = probs(net, Xseen), probs(net, Xun)
    cs, cu = ps.max(axis=1), pu.max(axis=1)
    prs, pru = ps.argmax(axis=1), pu.argmax(axis=1)
    rows = []
    for lo_ in (0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        ms = (cs >= lo_) & (cs < lo_ + 0.1)
        mu = (cu >= lo_) & (cu < lo_ + 0.1)
        if ms.sum() < 200 or mu.sum() < 200:
            continue
        a_s = float((prs[ms] == yseen[ms]).mean())
        a_u = float((pru[mu] == yun[mu]).mean())
        rows.append({'band': '%.1f-%.1f' % (lo_, lo_ + 0.1), 'n_seen': int(ms.sum()), 'n_unseen': int(mu.sum()),
                     'acc_seen': a_s, 'acc_unseen': a_u, 'gap': a_s - a_u})
    return rows


for seed in (0, 1, 2):
    rng = np.random.default_rng(seed)
    net = GlassNetPhase2(K=D['num_concepts'], R=D['num_rules'], rng=rng,
                         concept_hidden=D['concept_hidden'], concept_depth=D['concept_depth'])
    opt = SGD(net.parameters(), lr=D['start_learning_rate'], momentum=D['momentum'])
    bpe = len(Xtr) // D['batch_size']
    for ep in range(D['max_epochs']):
        order = rng.permutation(len(Xtr))
        for b in range(bpe):
            i = order[b * D['batch_size']:(b + 1) * D['batch_size']]
            xb = Tensor(np.asarray(Xtr[i], dtype=np.float32))
            f = net.forward(xb)
            loss = (soft_ce(f['logits'], ytr[i])
                    + D['concept_loss_alpha'] * bce_logits(f['concept_pre'], np.asarray(Ctr[i], dtype=np.float32))
                    + D['l1_lambda'] * l1_sum(net.rules.W))
            opt.zero_grad()
            loss.backward()
            opt.step()
    net.prune_rule_connections(keep=D['prune_keep_connections'])
    acc = predict_acc(net, Xte, yte)
    idx = rng.permutation(len(Xtr))[:10000]
    rows = matched_confidence(net, Xtr[idx], ytr[idx], Xte, yte)
    worst = max(rows, key=lambda r: r['gap']) if rows else None
    res = {'seed': seed, 'accuracy': acc, 'bands': rows,
           'worst_gap': worst['gap'] if worst else None,
           'worst_band': worst['band'] if worst else None,
           'max_abs_gap': max(abs(r['gap']) for r in rows) if rows else None}
    json.dump(res, open('/tmp/fam_s%d.json' % seed, 'w'), indent=1)
    print('RESULT fam seed %d: acc %.2f%% | worst gap %+.2f at %s | max abs gap %.2f | bands %d'
          % (seed, 100 * acc, 100 * (worst['gap'] if worst else 0), worst['band'] if worst else '-',
             100 * (res['max_abs_gap'] or 0), len(rows)), flush=True)

print('OUTCOME familiarity-arm COMPLETE')
