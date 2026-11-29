"""glassnet.optim — gradient descent with a manual learning rate, and optional momentum.

Plain SGD (momentum 0) is what Phase 1 demands and is still the default, byte for byte.

Momentum exists because of a measurement, not a fashion: widening the rule layer from 30 to 60 rules did not beat 85.75% held-out, so
capacity is not the lever and the next suspect is the learning rule itself. Heavy-ball momentum keeps a running velocity so directions
that stay useful across steps accumulate and directions that flip cancel out, which is a change to how the model learns rather than to
how big it is. Hand-written here, three lines, no library.

    v <- momentum * v - lr * grad
    param <- param + v
"""

import numpy as np


class SGD:
    def __init__(self, parameters, lr, momentum=0.0):
        self.params = [p for p in parameters if p.requires_grad]
        self.lr = float(lr)
        self.momentum = float(momentum)
        if not 0.0 <= self.momentum < 1.0:
            raise ValueError("momentum must be in [0, 1), got %r" % (momentum,))
        # one velocity per parameter, created lazily so a plain run allocates nothing extra
        self.vel = [np.zeros_like(p.data) for p in self.params] if self.momentum else None

    def zero_grad(self):
        for p in self.params:
            p.grad = None

    def step(self):
        for i, p in enumerate(self.params):
            if p.grad is None:
                raise RuntimeError(
                    f"no gradient for {p.name!r} — did you call backward()?")
            if self.momentum:
                self.vel[i] = self.momentum * self.vel[i] - self.lr * p.grad
                p.data = p.data + self.vel[i]
            else:
                p.data = p.data - self.lr * p.grad


class RMSProp:
    """Per-weight adaptive step size, written from scratch: three lines of arithmetic.

    Why: a single learning rate is wrong for every weight at once. Weights whose gradient keeps pointing the same way should move fast;
    weights whose gradient keeps flipping should move slowly. This divides each weight's step by the running size of its own recent
    gradients, which is a change to how the model LEARNS rather than to how big it is - the same reason momentum was tried.

        s <- beta*s + (1-beta)*grad^2
        param <- param - lr * grad / (sqrt(s) + eps)

    Optional heavy-ball momentum rides on top, so the two learning-rule changes can be separated or combined.
    """

    def __init__(self, parameters, lr, beta=0.9, eps=1e-8, momentum=0.0):
        self.params = [p for p in parameters if p.requires_grad]
        self.lr = float(lr)
        self.beta = float(beta)
        self.eps = float(eps)
        self.momentum = float(momentum)
        self.s = [np.zeros_like(p.data) for p in self.params]
        self.vel = [np.zeros_like(p.data) for p in self.params] if self.momentum else None

    def zero_grad(self):
        for p in self.params:
            p.grad = None

    def step(self):
        for i, p in enumerate(self.params):
            if p.grad is None:
                raise RuntimeError(f"no gradient for {p.name!r} - did you call backward()?")
            self.s[i] = self.beta * self.s[i] + (1.0 - self.beta) * (p.grad * p.grad)
            g = p.grad / (np.sqrt(self.s[i]) + self.eps)
            if self.momentum:
                self.vel[i] = self.momentum * self.vel[i] - self.lr * g
                p.data = p.data + self.vel[i]
            else:
                p.data = p.data - self.lr * g
