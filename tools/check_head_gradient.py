"""Gradient check for the honesty head's hand-written backward pass.

Same rule as every other hand-written gradient in this project: it is not trusted until a numerical check agrees. The head is fitted by explicit
analytic gradients in tools/train_honesty_head_arm.py, so this rebuilds one step of those gradients and compares them against central differences of
the binary cross-entropy, in float64. If they disagree, the honesty-head results are void and the arm must not be reported.
"""
import sys

sys.path.insert(0, '.')
import numpy as np

src = open('tools/train_honesty_head_arm.py').read()
start = src.index('class Head:')
end = src.index('def state_of')
ns = {'np': np, 'HID': 16, 'K': 14, 'R': 30}
exec(src[start:end], ns)
Head = ns['Head']

rng = np.random.default_rng(1)
n_in, hidden = 41, 16
h = Head(n_in=n_in, hidden=hidden, rng=rng)
X = rng.standard_normal((8, n_in))
y = (rng.random(8) > 0.5).astype(np.float64)


def bce(p, t):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return float(-(t * np.log(p) + (1 - t) * np.log(1 - p)).mean())


def loss_of(hh):
    _, _, z2 = hh.forward(X)
    return bce(1.0 / (1.0 + np.exp(-z2)), y)


# analytic, exactly as the trainer computes them
z1, a1, z2 = h.forward(X)
p = 1.0 / (1.0 + np.exp(-z2))
dz2 = (p - y)[:, None] / len(X)
gW2 = a1.T @ dz2
gb2 = dz2.sum(axis=0)
da1 = dz2 @ h.W2.T
dz1 = da1 * (z1 > 0)
gW1 = X.T @ dz1
gb1 = dz1.sum(axis=0)

eps = 1e-6


def numeric_of(arr):
    g = np.zeros_like(arr)
    it = np.nditer(arr, flags=['multi_index'])
    for _ in it:
        i = it.multi_index
        orig = arr[i]
        arr[i] = orig + eps
        up = loss_of(h)
        arr[i] = orig - eps
        dn = loss_of(h)
        arr[i] = orig
        g[i] = (up - dn) / (2 * eps)
    return g


checks = [('W1', h.W1, gW1), ('b1', h.b1, gb1), ('W2', h.W2, gW2), ('b2', h.b2, gb2)]
worst = 0.0
for name, arr, analytic in checks:
    num = numeric_of(arr)
    diff = float(np.abs(analytic - num).max())
    worst = max(worst, diff)
    print('%-3s max abs diff %.3e  -> %s' % (name, diff, 'PASS' if diff < 1e-8 else 'FAIL'))
print('worst %.3e' % worst)
print('PASS' if worst < 1e-8 else 'FAIL - the honesty head results would be void')
print('OUTCOME head-gradcheck COMPLETE')
