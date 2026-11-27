"""Subtraction with the borrow supervised at EVERY column - the fix for the 66.14% composition failure.

WHAT WAS WRONG
    lens/calc_sub.py trained only on two-digit pairs. In that setting the borrow LEAVING the tens column is always 0, so nothing ever
    supervised it, and its gradient was set to zero. Composition therefore chained column 3 and beyond onto an untrained output:
    66.14% exact over 3-6 digit subtraction, falling to 38.00% at six digits, while two digits were 100.00%.
    Addition never had this hole, because its carry output is supervised whenever a third digit exists - and addition composes at
    100.00%.

WHAT THIS DOES
    Trains on whole multi-column subtractions, width 2 to 5 chosen per batch, so every intermediate borrow bit carries a loss at every
    column. Same cell, same hand-written gradients, same numerical gate - only the training distribution and the loss coverage change,
    which is one variable.

PREDICTION (written before running)
    composed 3-6 digit subtraction >= 95.00% exact, against 66.14% for the two-digit-trained cell.
FALSIFIER
    < 80.00% means the borrow bit is not the explanation either, and the multi-column chaining itself is the next suspect.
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


def digits_of(values, width, col):
    """The digit at column `col` counting from the units end (col 0 = units)."""
    return (values // (10 ** col)) % 10


def multi_forward(p, a, b, width):
    """All columns, units first. Returns per-column outputs plus the cache needed for backward."""
    n = a.shape[0]
    borrow = np.zeros(n, dtype=p["W1"].dtype)
    cols = []
    for col in range(width):
        da = digits_of(a, width, col).astype(np.int64)
        db = digits_of(b, width, col).astype(np.int64)
        X = np.zeros((n, N_IN), dtype=p["W1"].dtype)
        rows = np.arange(n)
        X[rows, da] = 1.0
        X[rows, 10 + db] = 1.0
        X[:, 20] = borrow
        h = np.maximum(X @ p["W1"] + p["b1"], 0.0)
        z = h @ p["W2"] + p["b2"]
        zs = z[:, :10] - z[:, :10].max(axis=1, keepdims=True)
        e = np.exp(zs)
        p_digit = e / e.sum(axis=1, keepdims=True)
        borrow_out = 1.0 / (1.0 + np.exp(-z[:, 10]))
        cols.append({"X": X, "h": h, "z": z, "p": p_digit, "bw": borrow_out, "col": col})
        borrow = borrow_out          # NOT hardened here: the cell must cope with a soft borrow, same as in training
    return cols


def multi_loss_and_grads(p, a, b, width):
    n = a.shape[0]
    cols = multi_forward(p, a, b, width)
    rows = np.arange(n)
    loss = 0.0
    eps = 1e-12
    for c in cols:
        col = c["col"]
        true_digit = ((a - b) // (10 ** col)) % 10        # digit of the difference, NOT difference of digits
        # true borrow INTO this column: whether the difference of the lower part is negative
        lower_a = a % (10 ** col) if col else np.zeros(n, dtype=np.int64)
        lower_b = b % (10 ** col) if col else np.zeros(n, dtype=np.int64)
        true_borrow_in = (lower_a < lower_b).astype(np.float64)
        if col < width - 1:
            # only intermediate borrows get a loss: the top column's borrow out would mean a negative result
            lower_a_next = a % (10 ** (col + 1))
            lower_b_next = b % (10 ** (col + 1))
            true_borrow_out = (lower_a_next < lower_b_next).astype(np.float64)
        else:
            true_borrow_out = None
        c["true_digit"] = true_digit
        c["true_bw_out"] = true_borrow_out
        loss += -np.log(c["p"][rows, true_digit] + eps).mean()
        if true_borrow_out is not None:
            loss += -(true_borrow_out * np.log(c["bw"] + eps) + (1 - true_borrow_out) * np.log(1 - c["bw"] + eps)).mean()

    dW1 = np.zeros_like(p["W1"]); db1 = np.zeros_like(p["b1"])
    dW2 = np.zeros_like(p["W2"]); db2 = np.zeros_like(p["b2"])
    incoming = None
    for c in reversed(cols):          # borrow flows units -> tens -> ..., so gradients flow back the other way
        col = c["col"]
        dz = np.zeros_like(c["z"])
        dz[:, :10] = c["p"]
        dz[rows, c["true_digit"]] -= 1.0
        dz[:, :10] /= n
        bit_grad = np.zeros(n)
        if c["true_bw_out"] is not None:
            bit_grad += (c["bw"] - c["true_bw_out"]) / n
        if incoming is not None:
            bit_grad += incoming * c["bw"] * (1.0 - c["bw"])
        dz[:, 10] = bit_grad
        dW2 += c["h"].T @ dz
        db2 += dz.sum(axis=0)
        dhp = (dz @ p["W2"].T) * (c["h"] > 0)
        dW1 += c["X"].T @ dhp
        db1 += dhp.sum(axis=0)
        incoming = (dhp @ p["W1"].T)[:, 20]
    scale = 1.0 / width
    return loss * scale, {"W1": dW1 * scale, "b1": db1 * scale, "W2": dW2 * scale, "b2": db2 * scale}


def subtract_long(p, xs, ys):
    xs = np.asarray(xs, dtype=np.int64); ys = np.asarray(ys, dtype=np.int64)
    width = max(len(str(int(v))) for v in xs)
    cols = multi_forward(p, xs, ys, width)
    result = np.zeros(len(xs), dtype=np.int64)
    for c in cols:
        result = result + c["p"].argmax(axis=1) * (10 ** c["col"])
    return result


def gradient_check(seed=7):
    rng = np.random.default_rng(seed)
    p = init_params(seed=seed, dtype=np.float64)
    a = rng.integers(3000, 9999, size=16)
    b = rng.integers(0, 3000, size=16)
    _, grads = multi_loss_and_grads(p, a, b, 4)
    worst_abs, worst_rel, worst = 0.0, 0.0, ""
    eps = 1e-6
    for name in ("W1", "b1", "W2", "b2"):
        allidx = list(np.ndindex(p[name].shape))
        take = allidx if p[name].size <= 40 else [allidx[i] for i in rng.choice(len(allidx), 40, replace=False)]
        for idx in take:
            o = p[name][idx]
            p[name][idx] = o + eps
            lp, _ = multi_loss_and_grads(p, a, b, 4)
            p[name][idx] = o - eps
            lm, _ = multi_loss_and_grads(p, a, b, 4)
            p[name][idx] = o
            num = (lp - lm) / (2 * eps)
            d = abs(num - grads[name][idx])
            worst_rel = max(worst_rel, d / max(1e-8, abs(num) + abs(grads[name][idx])))
            if d > worst_abs:
                worst_abs, worst = d, "%s%s" % (name, idx)
    ok = worst_abs < 1e-6
    print("GRADIENT CHECK  max_abs_err=%.3e  max_rel_err=%.3e  worst=%s  %s" % (worst_abs, worst_rel, worst, "PASS" if ok else "FAIL"))
    return ok


def train(steps=12000, lr=0.4, seed=0, log_every=3000):
    p = init_params(seed=seed, dtype=np.float32)
    g = np.random.default_rng(seed + 3)
    for s in range(1, steps + 1):
        width = int(g.choice([2, 3, 4, 5]))
        lo = 10 ** (width - 1)
        hi = 10 ** width - 1
        a = g.integers(lo, hi, 512)
        b = np.array([g.integers(0, av + 1) for av in a])
        loss, grads = multi_loss_and_grads(p, a, b, width)
        for k in p:
            p[k] -= lr * grads[k].astype(p[k].dtype)
        if s % log_every == 0:
            tr = []
            for w in (2, 3, 4, 5):
                ta = g.integers(10 ** (w - 1), 10 ** w, 200)
                tb = np.array([g.integers(0, av + 1) for av in ta])
                tr.append(100.0 * (subtract_long(p, ta, tb) == ta - tb).mean())
            print("step %5d  loss %.5f  train exact by width 2-5: %s" % (s, loss, " ".join("%.1f%%" % v for v in tr)))
    return p


def composed_test(p):
    rng = np.random.default_rng(20261127)
    ok_tot = n_tot = 0
    for width in (3, 4, 5, 6):
        lo, hi = 10 ** (width - 1), 10 ** width - 1
        xs = rng.integers(lo, hi, 1000)
        ys = np.array([rng.integers(0, x + 1) for x in xs])
        got = subtract_long(p, xs, ys)
        ok = int((got == xs - ys).sum())
        ok_tot += ok; n_tot += len(xs)
        print("  %d-digit : %4d/%4d exact = %6.2f%%" % (width, ok, len(xs), 100.0 * ok / len(xs)))
        if ok < len(xs):
            for i in np.where(got != xs - ys)[0][:2]:
                print("      %d - %d -> said %d, true %d" % (xs[i], ys[i], got[i], xs[i] - ys[i]))
    acc = 100.0 * ok_tot / n_tot
    print("\nFINAL  composed 3-6 digit: %d/%d = %.2f%%   [two-digit-trained cell: 66.14%%]" % (ok_tot, n_tot, acc))
    print("FINAL  prediction >= 95.00%%  falsifier < 80.00%%  -> %s" % ("PREDICTION MET" if acc >= 95.0 else ("FALSIFIER FIRED" if acc < 80.0 else "IN BETWEEN, NO VERDICT")))
    return acc


if __name__ == "__main__":
    if not gradient_check():
        print("REFUSING TO TRAIN: gradient check failed")
        sys.exit(1)
    p = train(int(sys.argv[1]) if len(sys.argv) > 1 else 12000)
    np.savez(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "lens", "runs", "calc_sub_chain.npz"), **p)
    print("saved lens/runs/calc_sub_chain.npz")
    composed_test(p)
