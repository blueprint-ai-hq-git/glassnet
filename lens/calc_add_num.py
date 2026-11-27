"""Column-addition cell, ONE VARIABLE CHANGED against lens/calc_add.py: the digit representation.

WHAT CHANGED
    calc_add.py fed each digit as a 10-slot one-hot vector. That learns 10 unrelated symbols, so a digit it never saw has no
    position in the space, and it scored 55.00% exact on unseen digits 7-9 while scoring 100.00% on the seen digits 0-6. The
    failures were every column that received a carry while showing an unseen digit.
    Here the same cell, same data, same split, same loss, same optimiser - but a digit arrives as a single number scaled to
    0..1 (d/9). Now 7 sits between 6 and 8 instead of pointing in an unrelated direction, so an unseen digit is an interpolation
    of seen ones. Nothing else is touched: two operands' digits plus the arriving carry in, one sum digit plus one carry out.

PREDICTION (written before running)
    unseen-digit exact match >= 85.00% on the same 900 unseen sums, against 55.00% for the one-hot cell.
FALSIFIER
    < 60.00% means the representation was not the cause and the carry-generalisation failure lives somewhere else (capacity,
    the hard sigmoid carry, or the two-column wiring) - which would close the representation hypothesis.
"""

import sys
import numpy as np

H = 32
N_IN = 3          # a_digit/9, b_digit/9, carry in
N_OUT = 11        # 10 sum-digit logits + 1 carry logit


def init_params(seed=0, dtype=np.float64):
    rng = np.random.default_rng(seed)
    return {
        "W1": (rng.standard_normal((N_IN, H)) * 0.6).astype(dtype),
        "b1": np.zeros(H, dtype=dtype),
        "W2": (rng.standard_normal((H, N_OUT)) * 0.4).astype(dtype),
        "b2": np.zeros(N_OUT, dtype=dtype),
    }


def _cell(p, da, db, carry_in):
    n = da.shape[0]
    X = np.empty((n, N_IN), dtype=p["W1"].dtype)
    X[:, 0] = da / 9.0
    X[:, 1] = db / 9.0
    X[:, 2] = carry_in
    h = np.maximum(X @ p["W1"] + p["b1"], 0.0)
    z = h @ p["W2"] + p["b2"]
    zs = z[:, :10] - z[:, :10].max(axis=1, keepdims=True)
    e = np.exp(zs)
    p_digit = e / e.sum(axis=1, keepdims=True)
    carry_out = 1.0 / (1.0 + np.exp(-z[:, 10]))
    return X, h, z, p_digit, carry_out


def forward(p, a, b):
    X1, h1, z1, p1, c1 = _cell(p, a % 10, b % 10, np.zeros(a.shape[0], dtype=p["W1"].dtype))
    X2, h2, z2, p2, c2 = _cell(p, a // 10, b // 10, c1)
    return (p1, c1, p2, c2), (X1, h1, z1, p1, c1, X2, h2, z2, p2, c2)


def loss_and_grads(p, a, b):
    n = a.shape[0]
    _, cache = forward(p, a, b)
    X1, h1, z1, p1, c1, X2, h2, z2, p2, c2 = cache
    carry1 = ((a % 10 + b % 10) >= 10).astype(np.float64)
    d0 = (a + b) % 10
    d1 = ((a // 10 + b // 10 + carry1.astype(int)) % 10)
    hundreds = ((a // 10 + b // 10 + carry1.astype(int)) >= 10).astype(np.float64)
    eps = 1e-12
    loss = (-np.log(p1[np.arange(n), d0] + eps).mean()
            - np.log(p2[np.arange(n), d1] + eps).mean()
            - (hundreds * np.log(c2 + eps) + (1 - hundreds) * np.log(1 - c2 + eps)).mean())

    dz2 = np.zeros_like(z2)
    dz2[:, :10] = p2
    dz2[np.arange(n), d1] -= 1.0
    dz2[:, :10] /= n
    dz2[:, 10] = (c2 - hundreds) / n
    dW2 = h2.T @ dz2
    db2 = dz2.sum(axis=0)
    dz2p = (dz2 @ p["W2"].T) * (h2 > 0)
    dW1 = X2.T @ dz2p
    db1 = dz2p.sum(axis=0)
    dcarry1 = (dz2p @ p["W1"].T)[:, 2]

    dz1 = np.zeros_like(z1)
    dz1[:, :10] = p1
    dz1[np.arange(n), d0] -= 1.0
    dz1[:, :10] /= n
    dz1[:, 10] += dcarry1 * c1 * (1.0 - c1)
    dW2 = dW2 + h1.T @ dz1
    db2 = db2 + dz1.sum(axis=0)
    dz1p = (dz1 @ p["W2"].T) * (h1 > 0)
    dW1 = dW1 + X1.T @ dz1p
    db1 = db1 + dz1p.sum(axis=0)
    return loss, {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}


def predict(p, a, b):
    (p1, c1, p2, c2), _ = forward(p, a, b)
    return p1.argmax(axis=1) + 10 * p2.argmax(axis=1) + 100 * (c2 > 0.5).astype(int)


def gradient_check(seed=3):
    rng = np.random.default_rng(seed)
    p = init_params(seed=seed, dtype=np.float64)
    a = rng.integers(0, 100, size=24)
    b = rng.integers(0, 100, size=24)
    _, grads = loss_and_grads(p, a, b)
    worst_abs, worst_rel, worst = 0.0, 0.0, ""
    eps = 1e-6
    for name in ("W1", "b1", "W2", "b2"):
        allidx = list(np.ndindex(p[name].shape))
        take = allidx if p[name].size <= 40 else [allidx[i] for i in rng.choice(len(allidx), 40, replace=False)]
        for idx in take:
            o = p[name][idx]
            p[name][idx] = o + eps
            lp, _ = loss_and_grads(p, a, b)
            p[name][idx] = o - eps
            lm, _ = loss_and_grads(p, a, b)
            p[name][idx] = o
            num = (lp - lm) / (2 * eps)
            d = abs(num - grads[name][idx])
            worst_rel = max(worst_rel, d / max(1e-8, abs(num) + abs(grads[name][idx])))
            if d > worst_abs:
                worst_abs, worst, = d, "%s%s" % (name, idx)
    ok = worst_abs < 1e-6
    print("GRADIENT CHECK  max_abs_err=%.3e  max_rel_err=%.3e  worst=%s  %s" %
          (worst_abs, worst_rel, worst, "PASS" if ok else "FAIL"))
    return ok


def train(steps=6000, lr=0.5, seed=0, log_every=1000):
    p = init_params(seed=seed, dtype=np.float32)
    rng = np.random.default_rng(seed + 100)
    train_vals, test_vals = np.arange(70), np.arange(70, 100)
    ta = rng.choice(train_vals, 4096)
    tb = rng.choice(train_vals, 4096)
    for s in range(1, steps + 1):
        loss, g = loss_and_grads(p, ta, tb)
        for k in p:
            p[k] -= lr * g[k].astype(p[k].dtype)
        if s % log_every == 0:
            ia = rng.integers(0, 70, 512)
            ib = rng.integers(0, 70, 512)
            tr = (predict(p, ia, ib) == ia + ib).mean()
            ea = np.repeat(test_vals, len(test_vals))
            eb = np.tile(test_vals, len(test_vals))
            ex = (predict(p, ea, eb) == ea + eb).mean()
            print("step %5d  loss %.5f  seen-digits exact %.3f%%  UNSEEN-digits exact %.3f%%" %
                  (s, loss, 100 * tr, 100 * ex))
    ea = np.repeat(test_vals, len(test_vals))
    eb = np.tile(test_vals, len(test_vals))
    pred = predict(p, ea, eb)
    exact = float((pred == ea + eb).mean())
    print("\nFINAL  params=%d  representation=SCALED NUMBER (d/9)" % sum(v.size for v in p.values()))
    print("FINAL  exact match on 900 UNSEEN sums (digits 7-9): %.2f%%   [one-hot cell: 55.00%%]" % (100 * exact))
    miss = ea + eb != pred
    if miss.any():
        print("FINAL  first 5 misses: " + ", ".join("%d+%d said %d" % (ea[i], eb[i], pred[i])
                                                    for i in np.where(miss)[0][:5]))
    else:
        print("FINAL  zero misses on the unseen grid")
    return p, exact


if __name__ == "__main__":
    if not gradient_check():
        print("REFUSING TO TRAIN: gradient check failed")
        sys.exit(1)
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 6000
    p, exact = train(steps=steps)
    np.savez(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "lens", "runs", "calc_add_num.npz"), **p)
    print("saved lens/runs/calc_add_num.npz")
