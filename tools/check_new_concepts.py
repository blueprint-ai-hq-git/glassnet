"""THE MISSING CONCEPTS: sleeve length, collar, hem position, fabric texture.

Yesterday's measurement said the vocabulary, not the rules, is the limit: a logistic regression on the model's 14 concept activations scores 89.02% on ten
classes (better than the whole model at 88.91) and 80.60% on the four confused garments, and between those four the concepts that barely differ are
vertical_edges (0.003), symmetry (0.000) and border_ink (0.003). Nothing in the vocabulary measures what a person uses to tell a shirt from a T-shirt from
a pullover from a coat, so these six are added - each one simple, measurable from a 28x28 grey image, and written down exactly:

  sleeve_width_top   mean width of ink in the top third, divided by 28. A garment with sleeves has ink out at the shoulders; a vest does not.
  sleeve_taper       sleeve_width_top minus the same measure in the bottom third. Long sleeves hold their width down the arm; short sleeves taper.
  neckline_gap       ink absence in a small window at the top centre: 1 - mean ink there. A T-shirt has a wide open neckline, a coat does not.
  collar_bulk        mean ink in a thin band just below that window, which is where a collar or a hood shows up.
  hem_row            the lowest row with more than 10% ink, divided by 28. A coat reaches the knees, a T-shirt does not.
  texture_energy     mean absolute pixel gradient inside the garment, normalised: fabric weave, ribbing and prints show up here, flat cloth does not.

BARS, written before any number exists (measured on the four confused classes and on all ten, using the same concepts-only logistic regression that beat
the full model yesterday: 89.02% ten-class, 80.60% four-class):
  - adding these six must lift the four-class concepts-only score by at least 2 points
  - it must not lower the ten-class concepts-only score
FALSIFIER: if the four-class score does not move, the missing distinction is not sleeve/collar/hem/texture and the vocabulary needs a different idea - the
honest public statement then stays "the concepts are the limit" without pretending this set fixed it.
"""
import json
import sys

sys.path.insert(0, '.')
import numpy as np

from glassnet.api import GlassNet
from glassnet.concepts import compute as compute_old_concepts
from glassnet.data import load as load_fmnist
from glassnet.tensor import to_numpy

FOUR = [0, 2, 4, 6]
NAMES4 = {0: 'T-shirt/top', 2: 'Pullover', 4: 'Coat', 6: 'Shirt'}


def new_concepts(X, batch=4096):
    """The six new numbers, vectorised over the batch. X is (N, 784) floats in [0, 1]."""
    out = np.zeros((len(X), 6), dtype=np.float32)
    for s in range(0, len(X), batch):
        img = np.asarray(X[s:s + batch], dtype=np.float32).reshape(-1, 28, 28)
        ink = img > 0.25                                  # a pixel counts as cloth above a quarter brightness
        width = ink.sum(axis=2) / 28.0                    # ink width per row
        out[s:s + batch, 0] = width[:, :9].mean(axis=1)                        # sleeve_width_top
        out[s:s + batch, 1] = width[:, :9].mean(axis=1) - width[:, 19:].mean(axis=1)   # sleeve_taper
        neck = ink[:, 3:8, 10:18].mean(axis=(1, 2))
        out[s:s + batch, 2] = 1.0 - neck                                       # neckline_gap
        out[s:s + batch, 3] = ink[:, 8:11, 9:19].mean(axis=(1, 2))             # collar_bulk
        rows = np.where(width.max(axis=1)[:, None] > 0, width > 0.10, False)
        lowest = np.array([np.max(np.where(r)[0]) if r.any() else 0 for r in rows], dtype=np.float32)
        out[s:s + batch, 4] = lowest / 28.0                                    # hem_row
        gy = np.abs(np.diff(img, axis=1)).mean(axis=(1, 2))
        gx = np.abs(np.diff(img, axis=2)).mean(axis=(1, 2))
        out[s:s + batch, 5] = (gx + gy) * 4.0                                  # texture_energy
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
n_tr = 20000
Xs_tr, ys_tr = Xtr[:n_tr], ytr[:n_tr]

print('computing the shipped 14 concepts and the 6 new ones ...', flush=True)
Htr_old, _, _ = compute_old_concepts(Xs_tr, None, None)
Hte_old, _, _ = compute_old_concepts(Xte, None, None)
Htr_new = new_concepts(Xs_tr)
Hte_new = new_concepts(Xte)

# a trained model is not needed for the ceiling test, but its concept head is what "the 14" means in practice,
# so the comparison below uses the raw shipped concept functions, which is the same thing the model names.

new_10, new_4 = float('nan'), float('nan')
label_map = {c: i for i, c in enumerate(FOUR)}
mtr = np.isin(ys_tr, FOUR); mte = np.isin(yte, FOUR)
ytr4 = np.array([label_map[int(v)] for v in ys_tr[mtr]])
yte4 = np.array([label_map[int(v)] for v in yte[mte]])

for tag, A_tr, A_te in (('shipped 14', Htr_old, Hte_old),
                        ('shipped 14 + new 6', np.hstack([Htr_old, Htr_new]), np.hstack([Hte_old, Hte_new])),
                        ('new 6 only', Htr_new, Hte_new)):
    par10 = softmax_fit(A_tr, ys_tr, 10)
    a10 = float((softmax_pred(A_te, par10) == yte).mean())
    par4 = softmax_fit(A_tr[mtr], ytr4, 4)
    a4 = float((softmax_pred(A_te[mte], par4) == yte4).mean())
    print('RESULT concepts %-18s ten-class %.2f%%   four-class %.2f%%' % (tag, 100 * a10, 100 * a4), flush=True)
    if tag.startswith('shipped 14 +'):
        new_10, new_4 = a10, a4

json.dump({'ten_class': new_10, 'four_class': new_4}, open('/tmp/new_concepts.json', 'w'), indent=1)
print('OUTCOME new-concepts COMPLETE')
