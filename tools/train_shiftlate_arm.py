"""LATE-AUGMENTATION ARM - train clean, then spend the last quarter of the budget on shifts.

Measured this morning (tools/train_genmem_arm.py, 4 budgets x 3 seeds): the shipped model generalises across pixel values and NOT across pixel
positions. Full data: seen 91.20%, unseen 87.95% (gap +3.25, so it is not memorising) but a ONE pixel shift drops held-out accuracy to 74.86% - a
13.1 point fall, past the 10-point bar written before that run - and two pixels to 48.07%, while gaussian noise costs almost nothing (86.28 at
sigma 0.10). So the weak axis is position, not noise.

This arm changes ONE thing: during training each image is shifted by a random -2..+2 pixels in both directions. Nothing else moves.

Two arms have already run. Augmenting from epoch 1 fixes position (one-pixel gap 13.99 -> 0.92) and costs 3.90 points of clean accuracy (83.58 against
87.48). Doubling the width recovers only about 1.2 of those points (84.59 and 84.96 across two seeds with shift above clean). So capacity is not the
price. The remaining hypothesis is WHEN the augmentation is applied: if the model first learns the shapes clean, then spends its last quarter of the
budget learning that they can move, it may keep the clean accuracy it earned early.

This arm changes one thing from the width-64 arm: the first 75% of epochs are clean, the last 25% are shift-augmented. Everything else identical.

BARS, written before any number exists:
  - clean held-out accuracy at least 86.5% (augment-from-start: 83.58; clean-trained baseline: 87.48)
  - one-pixel shift within 5 points of clean (augment-from-start achieved 0.92, so this must not regress)
  - two-pixel accuracy at least 75% (augment-from-start achieved 79.88%)
FALSIFIER: if clean accuracy comes back above 86.5% but the one-pixel gap widens past 5 points, then early exposure is what buys position invariance
and the trade is unavoidable at this architecture - which is a real answer, not a failure.

Three seeds, shipped configuration otherwise. Writes /tmp/shift_s<seed>.json and prints RESULT lines.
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
_, _, lo, hi = load_concepts(DATA_DIR)


def shift_batch(X, rng, max_shift=2):
    """Shift every image in the batch by its own random offset, filling with zeros. The one new thing."""
    img = X.reshape(-1, 28, 28)
    out = np.zeros_like(img)
    for i in range(len(img)):
        dy, dx = rng.integers(-max_shift, max_shift + 1, size=2)
        ys, yd = (slice(dy, 28), slice(0, 28 - dy)) if dy >= 0 else (slice(0, 28 + dy), slice(-dy, 28))
        xs, xd = (slice(dx, 28), slice(0, 28 - dx)) if dx >= 0 else (slice(0, 28 + dx), slice(-dx, 28))
        out[i, ys, xs] = img[i, yd, xd]
    return out.reshape(len(img), -1).astype(np.float32)


def predict_acc(net, X, y, batch=512):
    correct = 0
    for i in range(0, len(X), batch):
        lg = to_numpy(net.predict(np.asarray(X[i:i + batch], dtype=np.float32))['logits'].data)
        correct += int((lg.argmax(axis=1) == np.asarray(y[i:i + batch])).sum())
    return correct / len(X)


def shifted_eval(X, k):
    img = X.reshape(-1, 28, 28)
    out = np.zeros_like(img)
    out[:, k:, k:] = img[:, :28 - k, :28 - k]
    return out.reshape(len(img), -1)


def train_one(seed):
    rng = np.random.default_rng(seed)
    net = GlassNetPhase2(K=D['num_concepts'], R=D['num_rules'], rng=rng,
                         concept_hidden=D['concept_hidden'], concept_depth=D['concept_depth'])
    opt = SGD(net.parameters(), lr=D['start_learning_rate'], momentum=D['momentum'])
    bpe = len(Xtr) // D['batch_size']
    for ep in range(D['max_epochs']):
        order = rng.permutation(len(Xtr))
        for b in range(bpe):
            i = order[b * D['batch_size']:(b + 1) * D['batch_size']]
            if ep >= int(0.75 * D['max_epochs']):
                xb_np = shift_batch(np.asarray(Xtr[i], dtype=np.float32), rng)
            else:
                xb_np = np.asarray(Xtr[i], dtype=np.float32)
            cb = compute_concepts(xb_np, lo, hi)[0]      # concepts must be computed AFTER the shift, or the names lie
            f = net.forward(Tensor(xb_np))
            loss = (cross_entropy(f['logits'], ytr[i])
                    + D['concept_loss_alpha'] * bce_logits(f['concept_pre'], np.asarray(cb, dtype=np.float32))
                    + D['l1_lambda'] * l1_sum(net.rules.W))
            opt.zero_grad()
            loss.backward()
            opt.step()
        if ep in (0, 11, 23):
            print('  seed %d epoch %2d clean %.2f%% shift1 %.2f%%'
                  % (seed, ep + 1, 100 * predict_acc(net, Xte, yte), 100 * predict_acc(net, shifted_eval(Xte, 1), yte)), flush=True)
    net.prune_rule_connections(keep=D['prune_keep_connections'])
    return net


for seed in (0, 1, 2):
    net = train_one(seed)
    clean = predict_acc(net, Xte, yte)
    s1 = predict_acc(net, shifted_eval(Xte, 1), yte)
    s2 = predict_acc(net, shifted_eval(Xte, 2), yte)
    seen = predict_acc(net, Xtr[:5000], ytr[:5000])
    res = {'seed': seed, 'clean': clean, 'shift1': s1, 'shift2': s2, 'seen_subset': seen,
           'gap_to_clean_1px': clean - s1, 'params': int(sum(p.data.size for p in net.parameters()))}
    json.dump(res, open('/tmp/shiftlate_s%d.json' % seed, 'w'), indent=1)
    print('RESULT shiftlate seed %d: clean %.2f%% shift1 %.2f%% (%.2f behind clean) shift2 %.2f%% | seen-subset %.2f%% | params %d'
          % (seed, 100 * clean, 100 * s1, 100 * res['gap_to_clean_1px'], 100 * s2, 100 * seen, res['params']), flush=True)

print('OUTCOME shiftlate-arm COMPLETE')
