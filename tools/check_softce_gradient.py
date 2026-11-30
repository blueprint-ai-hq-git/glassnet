"""Gradient check for the soft-target cross-entropy used by the familiarity arm.

The rule for this project is that no gradient is trusted before a numerical check. That loss was written by hand in tools/train_familiarity_arm.py, so this
compares its analytic gradient against central differences, in float64, on a small random problem. If it does not match, the familiarity arm's results are
void and it must be stopped rather than reported.
"""
import sys

sys.path.insert(0, '.')
import numpy as np

from glassnet import tensor as T
from glassnet.tensor import Tensor

# THE ENGINE CASTS TO float32 BY DEFAULT, so float64 finite differences against float32 arithmetic cannot match: the first version of this
# checker reported a relative error of 1.000 on the SOFT loss and 7.965e-02 on the PLAIN loss, and the plain loss failing is what gave it away -
# the checker was broken, not the losses. A gradient check runs in float64 or it is measuring the cast.
T.set_default_dtype(np.float64)

# take the loss function out of the arm without running the arm's training loop
src = open('tools/train_familiarity_arm.py').read()
start = src.index('def soft_ce')
end = src.index('def predict_acc')
ns = {'np': np, 'Tensor': Tensor, 'CLASSES': 10, 'EPS': 0.10}
exec(src[start:end], ns)
soft_ce = ns['soft_ce']

rng = np.random.default_rng(0)
z0 = rng.standard_normal((4, 10)).astype(np.float64)
y = np.array([1, 3, 4, 7])


def loss_of(arr):
    t = Tensor(arr.copy(), requires_grad=True)
    return float(soft_ce(t, y).data)


# analytic
t = Tensor(z0.copy(), requires_grad=True)
loss = soft_ce(t, y)
loss.backward()
analytic = t.grad.copy()

# numerical, central differences
eps = 1e-6
numeric = np.zeros_like(z0)
for i in range(z0.shape[0]):
    for j in range(z0.shape[1]):
        up = z0.copy(); up[i, j] += eps
        dn = z0.copy(); dn[i, j] -= eps
        numeric[i, j] = (loss_of(up) - loss_of(dn)) / (2 * eps)

max_abs = float(np.abs(analytic - numeric).max())
denom = np.maximum(np.abs(analytic) + np.abs(numeric), 1e-12)
max_rel = float((np.abs(analytic - numeric) / denom).max())
print('soft-CE gradient check: max abs diff %.3e, max rel diff %.3e' % (max_abs, max_rel))
print('PASS' if max_abs < 1e-8 else 'FAIL - the familiarity arm results would be void')

# and the same check on the plain cross-entropy the shipped path uses, so the instrument itself is shown working
from glassnet.losses import cross_entropy
t2 = Tensor(z0.copy(), requires_grad=True)
l2 = cross_entropy(t2, y)
l2.backward()
a2 = t2.grad.copy()
n2 = np.zeros_like(z0)
for i in range(z0.shape[0]):
    for j in range(z0.shape[1]):
        up = z0.copy(); up[i, j] += eps
        dn = z0.copy(); dn[i, j] -= eps
        n2[i, j] = (float(cross_entropy(Tensor(up), y).data) - float(cross_entropy(Tensor(dn), y).data)) / (2 * eps)
print('plain-CE gradient check: max abs diff %.3e  -> %s'
      % (float(np.abs(a2 - n2).max()), 'PASS' if float(np.abs(a2 - n2).max()) < 1e-8 else 'FAIL'))
print('OUTCOME gradient-check COMPLETE')
