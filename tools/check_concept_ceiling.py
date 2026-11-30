"""IS THE CONCEPT LAYER THE BOTTLENECK, OR IS THE RULE LAYER LOSING WHAT IT CARRIES?

Yesterday's numbers: the four upper-body garments sit at 78.2% while the other six sit at 95.5%, the same images fail across seeds (Jaccard 0.654), and
only 60.4% of those errors have a closer wrong-class training image - so about four in ten are recoverable. The question that decides the next fix is
WHERE the information is lost:

  A. If the 14 named concepts already separate the four classes well, then the rule layer is losing information that is present, and the fix is inside the
     rules (or the pruning).
  B. If the concepts barely separate them, no rule layer can help and the fix is a NEW concept - the vocabulary is too coarse for these four labels.

The measurement needs no training of the big model: take the model's own concept activations, and fit a small linear classifier on those 14 numbers alone
for the four-class problem. That classifier's accuracy is the concept layer's own ceiling. Compare it against what the full model achieves on the same
images, and against a version trained on all ten classes (to check the concept ceiling is not an artefact of restricting to four).

BARS, written before any number exists:
  - if the concepts-only classifier reaches at least 85% on the four classes, the concepts are NOT the bottleneck (the rule layer is losing information)
  - if it reaches 75% or less while the full model gets 78%, then concepts and rules agree and the vocabulary is the limit - a new concept is needed
  - the middle band (75-85%) is reported as partly limiting, with the per-concept evidence beside it
REPORTED REGARDLESS: which concepts differ least between confused pairs, because that names the missing distinction.

Writes /tmp/concept_ceiling.json and prints RESULT lines.
"""
import json
import sys

sys.path.insert(0, '.')
import numpy as np

from glassnet.api import GlassNet
from glassnet.tensor import to_numpy

FOUR = [0, 2, 4, 6]
NAMES = {0: 'T-shirt/top', 2: 'Pullover', 4: 'Coat', 6: 'Shirt'}

m = GlassNet('fashion-mnist', seed=0, out_dir='/tmp/concept_ceiling')
m.train(silent=True)
net = m.model
names = list(net.concept_names)
print('concept names: %s' % ', '.join(names))


def concepts_of(X, batch=512):
    out = []
    for i in range(0, len(X), batch):
        out.append(to_numpy(net.predict(np.asarray(X[i:i + batch], dtype=np.float32))['concepts'].data))
    return np.concatenate(out).astype(np.float64)


def logits_of(X, batch=512):
    out = []
    for i in range(0, len(X), batch):
        out.append(to_numpy(net.predict(np.asarray(X[i:i + batch], dtype=np.float32))['logits'].data))
    return np.concatenate(out)


from glassnet.data import load as load_fmnist

Xtr, ytr, Xte, yte = load_fmnist('data/fashion')
Htr = concepts_of(Xtr[:20000])
ytr_s = ytr[:20000]
Hte = concepts_of(Xte)
lg = logits_of(Xte)
pred = lg.argmax(axis=1)


def softmax_fit(X, y, classes, epochs=600, lr=0.5, l2=1e-3):
    """Multinomial logistic regression written here: standardise, then plain gradient descent."""
    mu, sd = X.mean(axis=0), X.std(axis=0) + 1e-8
    Xs = (X - mu) / sd
    W = np.zeros((Xs.shape[1], classes))
    b = np.zeros(classes)
    Y = np.zeros((len(Xs), classes))
    Y[np.arange(len(Xs)), y] = 1.0
    for _ in range(epochs):
        z = Xs @ W + b
        z -= z.max(axis=1, keepdims=True)
        p = np.exp(z)
        p /= p.sum(axis=1, keepdims=True)
        g = (p - Y) / len(Xs)
        W -= lr * (Xs.T @ g + l2 * W)
        b -= lr * g.sum(axis=0)
    return mu, sd, W, b


def softmax_pred(X, params):
    mu, sd, W, b = params
    z = ((X - mu) / sd) @ W + b
    return z.argmax(axis=1)


# four-class problem, trained on concepts only
mask_tr = np.isin(ytr_s, FOUR)
mask_te = np.isin(yte, FOUR)
label_map = {c: i for i, c in enumerate(FOUR)}
ytr4 = np.array([label_map[int(v)] for v in ytr_s[mask_tr]])
yte4 = np.array([label_map[int(v)] for v in yte[mask_te]])
par4 = softmax_fit(Htr[mask_tr], ytr4, 4)
p4 = softmax_pred(Hte[mask_te], par4)
acc_concepts4 = float((p4 == yte4).mean())
genuine4 = np.array([label_map[int(v)] for v in yte[mask_te]])
# the full model's own accuracy on the same four classes, mapped the same way
pred4 = np.array([label_map.get(int(v), -1) for v in pred[mask_te]])
acc_model4 = float((pred4 == yte4).mean())
acc_model4_restricted = float((pred4[pred4 >= 0] == yte4[pred4 >= 0]).mean())
print('RESULT four-class: concepts-only classifier %.2f%%, full model %.2f%% (%d of its answers name a class outside the four)'
      % (100 * acc_concepts4, 100 * acc_model4_restricted, int((pred4 < 0).sum())))

# ten-class problem for comparison
par10 = softmax_fit(Htr, ytr_s, 10)
acc_concepts10 = float((softmax_pred(Hte, par10) == yte).mean())
acc_model10 = float((pred == yte).mean())
print('RESULT ten-class: concepts-only classifier %.2f%%, full model %.2f%%' % (100 * acc_concepts10, 100 * acc_model10))

# which concepts carry the least distinction between the confused classes
cent = {c: Htr[ytr_s == c].mean(axis=0) for c in FOUR}
print()
print('concept means per class (the four), and the pairwise gaps that matter:')
pairs = [(6, 0), (2, 4), (6, 2), (6, 4)]
for a, b in pairs:
    diff = np.abs(cent[a] - cent[b])
    order = np.argsort(diff)
    weakest = ', '.join('%s (%.3f)' % (names[i], diff[i]) for i in order[:3])
    strongest = ', '.join('%s (%.3f)' % (names[i], diff[i]) for i in order[-2:])
    print('RESULT pair %s vs %s: weakest concepts %s | strongest %s' % (NAMES[a], NAMES[b], weakest, strongest))

out = {'acc_concepts_four': acc_concepts4, 'acc_model_four': acc_model4_restricted,
       'acc_concepts_ten': acc_concepts10, 'acc_model_ten': acc_model10,
       'out_of_family_reads': int((pred4 < 0).sum()), 'n_four_test': int(mask_te.sum()),
       'concept_means': {NAMES[c]: cent[c].tolist() for c in FOUR}, 'concept_names': names}
json.dump(out, open('/tmp/concept_ceiling.json', 'w'), indent=1)
print('OUTCOME concept-ceiling COMPLETE')
