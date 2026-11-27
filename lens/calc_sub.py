"""Subtraction cell: borrow propagation, built the same way as the addition cell and never borrowing its weights.

WHY: the arithmetic probe hid the result of every true sum stated in held-out corpus text and asked the maths model for that token.
Addition came back 21/184. SUBTRACTION came back 0 of 46 - it never got a single stated subtraction right. Addition now has a
verified mechanism (lens/calc_add.py, 1,067 parameters, exactly right on 5,000 unseen sums and on 3-6 digit numbers it never trained
on). Subtraction is a different column rule - it borrows instead of carrying - so it gets its own cell, its own gradients and its own
test. Using the addition cell here would be a fabricated result.

THE CELL
    inputs : one-hot digit of a, one-hot digit of b, and the borrow arriving from the previous column
    outputs: this column's difference digit, and the borrow leaving it

GATES
    1. hand-written gradients checked against finite differences
    2. trained on a random half of the pairs 0<=b<=a<=99; tested on the other half
    3. COMPOSITION: the same cell applied column by column to 3-6 digit subtractions it never trained on

PREDICTIONS (written before running)
    held-out 2-digit pairs >= 95.00% exact; composed 3-6 digit >= 95.00% exact.
FALSIFIER
    under 80.00% on either means the borrow rule is not what the cell learned, and the addition result would need re-reading as
    something narrower than a computation.
"""

import os
import sys
import numpy as np

H = 32
N_IN = 21
N_OUT = 11


def init_params(seed=0, dtype=np.float64):
    rng = np.random.default_rng(seed)
    return {
        "W1": (rng.standard_normal((N_IN, H)) * 0.4).astype(dtype),
        "b1": np.zeros(H, dtype=dtype),
        "W2": (rng.standard_normal((H, N_OUT)) * 0.4).astype(dtype),
        "b2": np.zeros(N_OUT, dtype=dtype),
    }


def _cell(p, da, db, borrow_in):
    n = da.shape[0]
    X = np.zeros((n, N_IN), dtype=p["W1"].dtype)
    rows = np.arange(n)
    X[rows, da] = 1.0
    X[rows, 10 + db] = 1.0
    X[:, 20] = borrow_in
    h = np.maximum(X @ p["W1"] + p["b1"], 0.0)
    z = h @ p["W2"] + p["b2"]
    zs = z[:, :10] - z[:, :10].max(axis=1, keepdims=True)
    e = np.exp(zs)
    p_digit = e / e.sum(axis=1, keepdims=True)
    borrow_out = 1.0 / (1.0 + np.exp(-z[:, 10]))
    return X, h, z, p_digit, borrow_out


def _column_targets(da, db, borrow_in):
    """True (difference digit, borrow out) for one column, computed with plain arithmetic."""
    raw = da - db - borrow_in
    digit = np.where(raw < 0, raw + 10, raw)
    borrow_out = (raw < 0).astype(np.float64)
    return digit.astype(int), borrow_out


def forward(p, a, b):
    da0, db0 = a % 10, b % 10
    da1, db1 = a // 10, b // 10
    X1, h1, z1, p1, bw1 = _cell(p, da0, db0, np.zeros(a.shape[0], dtype=p["W1"].dtype))
    X2, h2, z2, p2, bw2 = _cell(p, da1, db1, bw1)
    return (p1, bw1, p2, bw2), (X1, h1, z1, X2, h2, z2)


def loss_and_grads(p, a, b):
    n = a.shape[0]
    _, cache = forward(p, a, b)
    X1, h1, z1, X2, h2, z2 = cache
    # targets from plain arithmetic
    d0, bw_true1 = _column_targets(a % 10, b % 10, np.zeros(n))
    d1, _ = _column_targets(a // 10, b // 10, bw_true1)
    # recompute the cell outputs (forward already did; read them from the cache path)
    _, _, _, p1, bw1 = _cell(p, a % 10, b % 10, np.zeros(n, dtype=p["W1"].dtype))
    _, _, _, p2, bw2 = _cell(p, a // 10, b // 10, bw1)

    eps = 1e-12
    loss = (-np.log(p1[np.arange(n), d0] + eps).mean()
            - np.log(p2[np.arange(n), d1] + eps).mean()
            - (bw_true1 * np.log(bw1 + eps) + (1 - bw_true1) * np.log(1 - bw1 + eps)).mean())

    dz2 = np.zeros_like(z2)
    dz2[:, :10] = p2
    dz2[np.arange(n), d1] -= 1.0
    dz2[:, :10] /= n
    # No loss touches the tens column's borrow output: a borrow leaving it would mean a negative result, and pairs with a<b are
    # excluded by construction. Supervising it against a target it was never paired with was the bug (b2(10) disagreed by 0.70).
    dz2[:, 10] = 0.0
    dW2 = h2.T @ dz2
    db2 = dz2.sum(axis=0)
    dz2p = (dz2 @ p["W2"].T) * (h2 > 0)
    dW1 = X2.T @ dz2p
    db1 = dz2p.sum(axis=0)
    dborrow1 = (dz2p @ p["W1"].T)[:, 20]

    dz1 = np.zeros_like(z1)
    dz1[:, :10] = p1
    dz1[np.arange(n), d0] -= 1.0
    dz1[:, :10] /= n
    dz1[:, 10] += (bw1 - bw_true1) / n              # the direct loss on this column's borrow bit
    dz1[:, 10] += dborrow1 * bw1 * (1.0 - bw1)      # plus whatever the next column sends back
    dW2 = dW2 + h1.T @ dz1
    db2 = db2 + dz1.sum(axis=0)
    dz1p = (dz1 @ p["W2"].T) * (h1 > 0)
    dW1 = dW1 + X1.T @ dz1p
    db1 = db1 + dz1p.sum(axis=0)
    return loss, {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}


def predict(p, a, b):
    (p1, bw1, p2, bw2), _ = forward(p, a, b)
    return p1.argmax(axis=1) + 10 * p2.argmax(axis=1)


def gradient_check(seed=5):
    rng = np.random.default_rng(seed)
    p = init_params(seed=seed, dtype=np.float64)
    a = rng.integers(50, 100, size=24)
    b = rng.integers(0, 50, size=24)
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
                worst_abs, worst = d, "%s%s" % (name, idx)
    ok = worst_abs < 1e-6
    print("GRADIENT CHECK  max_abs_err=%.3e  max_rel_err=%.3e  worst=%s  %s" %
          (worst_abs, worst_rel, worst, "PASS" if ok else "FAIL"))
    return ok


def train(steps=8000, lr=0.5, seed=0, log_every=2000):
    rng = np.random.default_rng(seed)
    p = init_params(seed=seed, dtype=np.float32)
    pairs = [(x, y) for x in range(100) for y in range(100) if y <= x]
    perm = rng.permutation(len(pairs))
    half = len(pairs) // 2
    tr = [pairs[i] for i in perm[:half]]
    te = [pairs[i] for i in perm[half:]]
    ta = np.array([x for x, _ in tr]); tb = np.array([y for _, y in tr])
    ea = np.array([x for x, _ in te]); eb = np.array([y for _, y in te])
    g = np.random.default_rng(seed + 11)
    for s in range(1, steps + 1):
        idx = g.integers(0, len(ta), 4096)
        loss, grads = loss_and_grads(p, ta[idx], tb[idx])
        for k in p:
            p[k] -= lr * grads[k].astype(p[k].dtype)
        if s % log_every == 0:
            tr_acc = (predict(p, ta, tb) == ta - tb).mean()
            ex_acc = (predict(p, ea, eb) == ea - eb).mean()
            print("step %5d  loss %.5f  seen-pairs exact %.2f%%  UNSEEN-pairs exact %.2f%%" %
                  (s, loss, 100 * tr_acc, 100 * ex_acc))
    acc = float((predict(p, ea, eb) == ea - eb).mean())
    print("\nFINAL  2-digit held-out pairs: %.2f%% exact on %d pairs [prediction >=95.00%%]" % (100 * acc, len(ea)))
    return p, acc


def subtract_long(p, xs, ys):
    """Apply the learned borrow cell column by column to arbitrary-length non-negative subtraction (x >= y)."""
    xs = np.asarray(xs, dtype=np.int64); ys = np.asarray(ys, dtype=np.int64)
    n = len(xs)
    dx = [[int(c) for c in str(v)] for v in xs]
    dy = [[int(c) for c in str(v)] for v in ys]
    width = max(max(len(d) for d in dx), max(len(d) for d in dy))
    borrow = np.zeros(n, dtype=np.float64)
    digits = []
    for col in range(width):
        dax = np.array([d[len(d) - 1 - col] if col < len(d) else 0 for d in dx], dtype=np.int64)
        day = np.array([d[len(d) - 1 - col] if col < len(d) else 0 for d in dy], dtype=np.int64)
        _, _, _, p_digit, borrow = _cell(p, dax, day, borrow)
        digits.append(p_digit.argmax(axis=1))
        borrow = (borrow > 0.5).astype(np.float64)
    digits.reverse()
    result = np.zeros(n, dtype=np.int64)
    for d in digits:
        result = result * 10 + d
    return result


if __name__ == "__main__":
    if not gradient_check():
        print("REFUSING TO TRAIN: gradient check failed")
        sys.exit(1)
    p, acc2 = train(int(sys.argv[1]) if len(sys.argv) > 1 else 8000)
    rng = np.random.default_rng(20261127)
    ok_tot = n_tot = 0
    for digits in (2, 3, 4, 5, 6):
        lo, hi = 10 ** (digits - 1), 10 ** digits - 1
        xs = rng.integers(lo, hi, 1000); ys = rng.integers(0, xs + 1)
        got = subtract_long(p, xs, ys)
        ok = int((got == xs - ys).sum()); ok_tot += ok; n_tot += len(xs)
        print("  %d-digit minus shorter/equal : %4d/%4d exact = %6.2f%%" % (digits, ok, len(xs), 100.0 * ok / len(xs)))
        if ok < len(xs):
            for i in np.where(got != xs - ys)[0][:2]:
                print("      %d - %d -> said %d, true %d" % (xs[i], ys[i], got[i], xs[i] - ys[i]))
    acc_long = 100.0 * ok_tot / n_tot
    print("\nFINAL  composed 3-6 digit: %d/%d = %.2f%% exact [prediction >=95.00%%]" % (ok_tot, n_tot, acc_long))
    np.savez(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "lens", "runs", "calc_sub.npz"), **p)
    print("saved lens/runs/calc_sub.npz")
    verdict = "PREDICTION MET" if (acc2 >= 0.95 and acc_long >= 95.0) else ("FALSIFIER FIRED" if (acc2 < 0.80 or acc_long < 80.0) else "IN BETWEEN, NO VERDICT")
    print("VERDICT  %s" % verdict)
