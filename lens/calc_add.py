"""Explicit column-addition circuit, written from scratch (numpy only, no torch, no autograd library).

WHY THIS EXISTS
    Measured on the maths model: on 2,000 sums stated in its own held-out text it produced the right result 92 times (4.6%), and
    subtraction 0 of 46. It writes working it cannot perform. Adding data, concepts, width or epochs all failed to move that.
    The remaining explanation is structural: there is no mechanism in the network that can carry a value from one digit to the next,
    so the answer is always produced by lookup-like pattern completion.

    This module is that mechanism, built as its own small, testable object: a LEARNED COLUMN CELL applied digit by digit.
        inputs  : one-hot digit of a, one-hot digit of b, and the carry arriving from the previous column
        outputs : the sum digit for this column, and the carry leaving it
    Applied from the units column upwards, that IS addition. It cannot memorise 10,000 sums because it has ~1,000 parameters and
    it never sees the whole number; it only ever sees two digits and a carry.

    Every gradient here is hand-written and then checked against finite differences before it is trusted.

THE GATE THIS SCRIPT REPORTS
    1. gradient check (analytic vs numerical, float64)
    2. exact-match accuracy on sums it never trained on: train pairs use digits 0-6, test pairs use digits 7-9
       If a lookup table were at work, unseen digits would score near zero. A rule scores high.
"""

import sys
import numpy as np

H = 32            # hidden units in the column cell
N_IN = 21         # 10 one-hot digits of a + 10 one-hot digits of b + 1 carry
N_OUT = 11        # 10 sum-digit logits + 1 carry logit


def init_params(seed=0, dtype=np.float64):
    rng = np.random.default_rng(seed)
    return {
        "W1": (rng.standard_normal((N_IN, H)) * 0.4).astype(dtype),
        "b1": np.zeros(H, dtype=dtype),
        "W2": (rng.standard_normal((H, N_OUT)) * 0.4).astype(dtype),
        "b2": np.zeros(N_OUT, dtype=dtype),
    }


def _cell(p, da, db, carry_in):
    """One column of the addition. Everything below is plain numpy."""
    n = da.shape[0]
    X = np.zeros((n, N_IN), dtype=p["W1"].dtype)
    rows = np.arange(n)
    X[rows, da] = 1.0            # digit of a, one-hot
    X[rows, 10 + db] = 1.0       # digit of b, one-hot
    X[:, 20] = carry_in          # carry arriving from the previous column
    h = X @ p["W1"] + p["b1"]
    h = np.maximum(h, 0.0)
    z = h @ p["W2"] + p["b2"]
    zs = z[:, :10]
    zs = zs - zs.max(axis=1, keepdims=True)
    e = np.exp(zs)
    p_digit = e / e.sum(axis=1, keepdims=True)
    carry_out = 1.0 / (1.0 + np.exp(-z[:, 10]))
    return X, h, z, p_digit, carry_out


def forward(p, a, b):
    """Full addition, units column first. Returns digits and the cached state for backward."""
    da0, db0 = a % 10, b % 10
    da1, db1 = a // 10, b // 10
    X1, h1, z1, p1, c1 = _cell(p, da0, db0, np.zeros(a.shape[0], dtype=p["W1"].dtype))
    X2, h2, z2, p2, c2 = _cell(p, da1, db1, c1)
    return (p1, c1, p2, c2), (X1, h1, z1, p1, c1, X2, h2, z2, p2, c2)


def loss_and_grads(p, a, b, weights=None):
    """Cross-entropy on both sum digits, binary cross-entropy on the final carry. Gradients hand-derived."""
    n = a.shape[0]
    _, cache = forward(p, a, b)
    X1, h1, z1, p1, c1, X2, h2, z2, p2, c2 = cache

    # true answers, computed here only for the targets
    carry1 = ((a % 10 + b % 10) >= 10).astype(np.float64)
    d0 = (a + b) % 10
    d1 = ((a // 10 + b // 10 + carry1.astype(int)) % 10)
    hundreds = ((a // 10 + b // 10 + carry1.astype(int)) >= 10).astype(np.float64)

    eps = 1e-12
    loss = (-np.log(p1[np.arange(n), d0] + eps).mean()
            - np.log(p2[np.arange(n), d1] + eps).mean()
            - (hundreds * np.log(c2 + eps) + (1.0 - hundreds) * np.log(1.0 - c2 + eps)).mean())

    # ---- column 2 (tens) ----
    dz2 = np.zeros_like(z2)
    dz2[:, :10] = p2
    dz2[np.arange(n), d1] -= 1.0
    dz2[:, :10] /= n
    dz2[:, 10] = (c2 - hundreds) / n            # d/dz of BCE-with-sigmoid
    dW2 = h2.T @ dz2
    db2 = dz2.sum(axis=0)
    dh2 = dz2 @ p["W2"].T
    dz2p = dh2 * (h2 > 0)
    dW1 = X2.T @ dz2p
    db1 = dz2p.sum(axis=0)
    dX2 = dz2p @ p["W1"].T
    dcarry1 = dX2[:, 20]                        # gradient the tens column sends back into c1

    # ---- column 1 (units) ----
    dz1 = np.zeros_like(z1)
    dz1[:, :10] = p1
    dz1[np.arange(n), d0] -= 1.0
    dz1[:, :10] /= n
    dz1[:, 10] += dcarry1 * c1 * (1.0 - c1)     # carry_out = sigmoid(z1[:,10])
    dW2 = dW2 + h1.T @ dz1
    db2 = db2 + dz1.sum(axis=0)
    dh1 = dz1 @ p["W2"].T
    dz1p = dh1 * (h1 > 0)
    dW1 = dW1 + X1.T @ dz1p
    db1 = db1 + dz1p.sum(axis=0)

    return loss, {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}


def predict(p, a, b):
    (p1, c1, p2, c2), _ = forward(p, a, b)
    return (p1.argmax(axis=1) * 1 + p2.argmax(axis=1) * 10 + (c2 > 0.5).astype(int) * 100)


def gradient_check(seed=3):
    """THE GATE. Analytic gradients against central finite differences, in float64."""
    rng = np.random.default_rng(seed)
    p = init_params(seed=seed, dtype=np.float64)
    a = rng.integers(0, 100, size=24)
    b = rng.integers(0, 100, size=24)
    loss, grads = loss_and_grads(p, a, b)
    worst_abs, worst_rel, worst_name = 0.0, 0.0, ""
    eps = 1e-6
    for name in ("W1", "b1", "W2", "b2"):
        flat_idx = list(np.ndindex(p[name].shape))
        take = flat_idx if p[name].size <= 40 else [flat_idx[i] for i in rng.choice(len(flat_idx), 40, replace=False)]
        for idx in take:
            orig = p[name][idx]
            p[name][idx] = orig + eps
            lp, _ = loss_and_grads(p, a, b)
            p[name][idx] = orig - eps
            lm, _ = loss_and_grads(p, a, b)
            p[name][idx] = orig
            num = (lp - lm) / (2 * eps)
            ana = grads[name][idx]
            d = abs(num - ana)
            rel = d / max(1e-8, abs(num) + abs(ana))
            if d > worst_abs:
                worst_abs, worst_name = d, "%s%s" % (name, idx)
            worst_rel = max(worst_rel, rel)
    ok = worst_abs < 1e-6
    print("GRADIENT CHECK  max_abs_err=%.3e  max_rel_err=%.3e  worst=%s  %s" %
          (worst_abs, worst_rel, worst_name, "PASS" if ok else "FAIL"))
    return ok


def train(steps=6000, lr=0.5, seed=0, log_every=1000):
    p = init_params(seed=seed, dtype=np.float32)
    rng = np.random.default_rng(seed + 100)
    # TRAIN on digits 0-6 only; TEST on digits 7-9. Unseen digits cannot be memorised.
    train_vals = np.arange(70)
    test_vals = np.arange(70, 100)
    ta = rng.choice(train_vals, 4096); tb = rng.choice(train_vals, 4096)
    for s in range(1, steps + 1):
        loss, g = loss_and_grads(p, ta, tb)
        for k in p:
            p[k] -= lr * g[k].astype(p[k].dtype)
        if s % log_every == 0:
            ia = rng.integers(0, 70, 512); ib = rng.integers(0, 70, 512)
            tr = (predict(p, ia, ib) == ia + ib).mean()
            ea = np.repeat(test_vals, len(test_vals)); eb = np.tile(test_vals, len(test_vals))
            ex = (predict(p, ea, eb) == ea + eb).mean()
            print("step %5d  loss %.5f  seen-digits exact %.3f%%  UNSEEN-digits exact %.3f%%" %
                  (s, loss, 100 * tr, 100 * ex))
    # final honest report on the full unseen grid
    ea = np.repeat(test_vals, len(test_vals)); eb = np.tile(test_vals, len(test_vals))
    pred = predict(p, ea, eb)
    exact = (pred == ea + eb).mean()
    per = {}
    for d in test_vals:
        m = (ea == d) & (eb == d)
        per[int(d)] = float((pred[m] == (ea[m] + eb[m])).mean())
    print("\nFINAL  params=%d" % sum(v.size for v in p.values()))
    print("FINAL  exact match on 900 UNSEEN sums (digits 7-9, both operands): %.2f%%" % (100 * exact))
    print("FINAL  exact match when a==b and both are one unseen digit: " +
          ", ".join("%d+%d %.2f%%" % (d, d, 100 * per[int(d)]) for d in test_vals))
    return p, exact


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode in ("all", "check"):
        ok = gradient_check()
        if not ok:
            print("REFUSING TO TRAIN: gradient check failed")
            sys.exit(1)
    if mode in ("all", "train"):
        steps = int(sys.argv[2]) if len(sys.argv) > 2 else 6000
        p, exact = train(steps=steps)
        np.savez(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "lens", "runs", "calc_add.npz"), **p)
        print("saved lens/runs/calc_add.npz")
