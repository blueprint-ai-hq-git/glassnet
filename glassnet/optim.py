"""glassnet.optim — plain gradient descent with a manual learning rate.
No momentum, no weight decay, no scheduler: exactly what Phase 1 demands."""


class SGD:
    """Plain gradient descent. lr_mul is an optional {name-prefix: multiplier} map so one group of parameters can learn at a
    different rate - added to test whether the concept layer is simply under-trained relative to the class head, which is a
    different hypothesis from "the concept loss needs more weight" (weighting the loss costs accuracy; re-timing it may not).
    """

    def __init__(self, parameters, lr, lr_mul=None):
        self.params = [p for p in parameters if p.requires_grad]
        self.lr = lr
        self.lr_mul = dict(lr_mul or {})

    def rate(self, p):
        for prefix, mult in self.lr_mul.items():
            if p.name and p.name.startswith(prefix):
                return self.lr * mult
        return self.lr

    def zero_grad(self):
        for p in self.params:
            p.grad = None

    def step(self):
        for p in self.params:
            if p.grad is None:
                raise RuntimeError(
                    f"no gradient for {p.name!r} — did you call backward()?")
            p.data = p.data - self.rate(p) * p.grad