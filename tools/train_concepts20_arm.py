"""TWENTY CONCEPTS - do sleeve, collar, hem and texture lift the LEARNED head?

Established today, in this order:
  - a logistic regression on the trained model's 14 LEARNED concept activations scores 89.02% on ten classes, better than the whole model (88.91%);
  - the 14 hand-written formulas on raw pixels score only 66.60%;
  - six new written concepts (sleeve_width_top, sleeve_taper, neckline_gap, collar_bulk, hem_row, texture_energy) lift the formulas from 66.60 to
    69.60 on ten classes and from 51.60 to 58.35 on the four confused garments.

So the missing distinction is real on the formula side. The open question is whether the model that actually ships gets better with those six supervised into
its concept head. This arm trains the shipped architecture with K=20 concepts - the original 14 plus these six - and changes nothing else.

The six are supervised as binary labels, each defined by a threshold on its continuous value measured over the TRAINING set (median for the ones with no
natural cut), so the labels are reproducible from the training data alone and no test information leaks into them.

BARS, written before any number exists (the shipped 14-concept model: 88.91% overall, 81.36% on the four confused garments, and its learned-activation
logistic regression 89.02% ten-class):
  - overall held-out accuracy must reach at least 89.5%
  - the four confused garments must reach at least 82.0%
  - the concepts-only classifier on the new learned activations is reported for comparison, since at 14 it already beat the full model
FALSIFIER: if the four-family score does not improve by at least 0.5 points, then the six concepts help the written formulas but not the learned head - which
would mean the head was already extracting that information and the formula result was measuring the formula's poverty, not the model's blind spot. That is a
real and publishable answer either way.

Three seeds. Writes /tmp/concepts20_s<seed>.json and prints RESULT lines.
"""
import json
import sys

sys.path.insert(0, '.')
import numpy as np

import glassnet.autopilot as ap
from glassnet.concepts import NAMES as BASE_CONCEPT_NAMES
from glassnet.concepts import compute as compute_base_concepts
from glassnet.data import load as load_fmnist
from glassnet.losses import bce_logits, cross_entropy, l1_sum
from glassnet.optim import SGD
from glassnet.phase2_model import GlassNetPhase2
from glassnet.tensor import Tensor, to_numpy

FOUR = [0, 2, 4, 6]
D = dict(ap.AUTO_PILOT_DEFAULTS)
D.update({'concept_depth': 2, 'concept_hidden': 64, 'num_rules': 30})
NEW_NAMES = ['sleeve_width_top', 'sleeve_taper', 'neckline_gap', 'collar_bulk', 'hem_row', 'texture_energy']


def new_raw(X, batch=4096):
    out = np.zeros((len(X), 6), dtype=np.float32)
    for s in range(0, len(X), batch):
        img = np.asarray(X[s:s + batch], dtype=np.float32).reshape(-1, 28, 28)
        ink = img > 0.25
        width = ink.sum(axis=2) / 28.0
        out[s:s + batch, 0] = width[:, :9].mean(axis=1)
        out[s:s + batch, 1] = width[:, :9].mean(axis=1) - width[:, 19:].mean(axis=1)
        out[s:s + batch, 2] = 1.0 - ink[:, 3:8, 10:18].mean(axis=(1, 2))
        out[s:s + batch, 3] = ink[:, 8:11, 9:19].mean(axis=(1, 2))
        rows = np.where(width.max(axis=1)[:, None] > 0, width > 0.10, False)
        out[s:s + batch, 4] = np.array([np.max(np.where(r)[0]) if r.any() else 0 for r in rows], dtype=np.float32) / 28.0
        out[s:s + batch, 5] = (np.abs(np.diff(img, axis=1)).mean(axis=(1, 2)) + np.abs(np.diff(img, axis=2)).mean(axis=(1, 2))) * 4.0
    return out


def softmax_fit(X, y, classes, epochs=600, lr=0.5, l2=1e-3):
    mu, sd = X.mean(axis=0), X.std(axis=0) + 1e-8
    Xs = (X - mu) / sd
    W = np.zeros((Xs.shape[1], classes)); b = np.zeros(classes)
    Y = np.zeros((len(Xs), classes)); Y[np.arange(len(Xs)), y] = 1.0
    for _ in range(epochs):
        z = Xs @ W + b; z -= z.max(axis=1, keepdims=True)
        p = np.exp(z); p /= p.sum(axis=1, keepdims=True)
        g = (p - Y) / len(Xs)
        W -= lr * (Xs.T @ g + l2 * W); b -= lr * g.sum(axis=0)
    return mu, sd, W, b


def softmax_pred(X, par):
    mu, sd, W, b = par
    return (((X - mu) / sd) @ W + b).argmax(axis=1)


Xtr, ytr, Xte, yte = load_fmnist('data/fashion')
Ctr14, _, _ = compute_base_concepts(Xtr, None, None)
Cte14, _, _ = compute_base_concepts(Xte, None, None)
Rtr = new_raw(Xtr)
Rte = new_raw(Xte)
med = np.median(Rtr, axis=0)
Ctr6 = (Rtr > med).astype(np.float32)          # thresholds fixed from the training set only
Cte6 = (Rte > med).astype(np.float32)
Ctr = np.hstack([Ctr14, Ctr6]).astype(np.float32)
Cte = np.hstack([Cte14, Cte6]).astype(np.float32)
NAMES = list(ap.AUTO_PILOT_DEFAULTS.get('concept_names', []) or [])
print('supervision: 14 shipped + 6 new binary labels (thresholds from training medians: %s)'
      % ', '.join('%.3f' % m for m in med), flush=True)

for seed in (0, 1, 2):
    rng = np.random.default_rng(seed)
    net = GlassNetPhase2(K=20, R=D['num_rules'], rng=rng, concept_hidden=D['concept_hidden'],
                         concept_depth=D['concept_depth'], concept_names=(list(BASE_CONCEPT_NAMES) + NEW_NAMES))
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
    net.prune_rule_connections(keep=D['prune_keep_connections'])

    pred, H = [], []
    for i in range(0, len(Xte), 512):
        out = net.predict(np.asarray(Xte[i:i + 512], dtype=np.float32))
        pred.append(to_numpy(out['logits'].data).argmax(axis=1))
        H.append(to_numpy(out['concepts'].data))
    pred = np.concatenate(pred)
    H = np.concatenate(H).astype(np.float64)
    m4 = np.isin(yte, FOUR)
    acc = float((pred == yte).mean())
    acc4 = float((pred[m4] == yte[m4]).mean())

    # concepts-only ceiling on the NEW learned activations, fitted on a training slice
    hidx = np.random.default_rng(100 + seed).permutation(len(Xtr))[:20000]
    Htr_l = []
    for i in range(0, len(hidx), 512):
        out = net.predict(np.asarray(Xtr[hidx[i:i + 512]], dtype=np.float32))
        Htr_l.append(to_numpy(out['concepts'].data))
    Htr_l = np.concatenate(Htr_l).astype(np.float64)
    par = softmax_fit(Htr_l, ytr[hidx], 10)
    concepts_acc = float((softmax_pred(H, par) == yte).mean())

    res = {'seed': seed, 'accuracy': acc, 'family_accuracy': acc4, 'concepts_only': concepts_acc,
           'params': int(sum(p.data.size for p in net.parameters()))}
    json.dump(res, open('/tmp/concepts20_s%d.json' % seed, 'w'), indent=1)
    print('RESULT concepts20 seed %d: overall %.2f%% | four-family %.2f%% | concepts-only on its own activations %.2f%% | params %d'
          % (seed, 100 * acc, 100 * acc4, 100 * concepts_acc, res['params']), flush=True)

print('OUTCOME concepts20-arm COMPLETE')
