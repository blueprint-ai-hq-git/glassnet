"""Multiplication cell, restructured: predict the COLUMN SUM as one class instead of a digit plus a carry.

WHAT THE DIAGNOSTIC PROVED (lens/calc_mul_diag.py, and the follow-up probe)
    * with no incoming carry the old cell is perfect: 2073/2073 and 3322/3322 = 100.00%
    * with an incoming carry it is blind: 0/283 = 0.00%, 121/2322 = 5.21%
    * the carry input IS wired (gradient mass 1.860e+00 into W1 rows 20-29), and the carry PREDICTION head is 83-88% accurate
    * feeding it the TRUE carry still leaves the digit wrong at columns beyond the first: 35.93% at two digits, 31.23% at three
    so the cell could not compute (digit x multiplier-digit + carry) mod 10 at all. The failure is the mod-10 wrap plus an addition,
    split across two output heads, not capacity and not representation.

THIS VERSION
    One column now asks a single question with a single answer: given a digit d, a multiplier digit m and a carry c, what is
    d*m + c? That value lies in 0..81, so it is an 82-way classification. The output digit is that value mod 10 and the carry to the
    next column is that value // 10 - both DERIVED, so the cell never has to do modular arithmetic itself and there is no second head
    to get out of step.

    It is honest about what it is: a learned per-column table over (digit, multiplier digit, carry) - 900 possible inputs - applied
    column by column so it composes to any length. That is exactly the algorithm on paper, and the test below includes lengths it was
    never trained on.

PREDICTIONS
    2x2, 3x3, 4x4 digit products >= 95.00% exact, against 8.40% for the digit-plus-carry version.
FALSIFIER
    under 80.00% means the column decomposition itself is wrong and multiplication needs a different structure entirely.
"""

import os
import sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from lens.calc_long import load_cell, add_numbers

H = 64
N_IN = 30          # 10 one-hot multiplicand digit + 10 one-hot multiplier digit + 10 one-hot carry (0..9)
N_OUT = 91         # d*m + carry, as one class from 0 to 90 (9x9+9 = 90; the natural carry never exceeds 8 but the alphabet does)


def init_params(seed=0, dtype=np.float64):
    rng = np.random.default_rng(seed)
    return {
        "W1": (rng.standard_normal((N_IN, H)) * 0.3).astype(dtype),
        "b1": np.zeros(H, dtype=dtype),
        "W2": (rng.standard_normal((H, N_OUT)) * 0.2).astype(dtype),
        "b2": np.zeros(N_OUT, dtype=dtype),
    }


def _softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def _column(p, da, db, dc=None):
    n = da.shape[0]
    X = np.zeros((n, N_IN), dtype=p["W1"].dtype)
    rows = np.arange(n)
    X[rows, da] = 1.0
    X[rows, 10 + db] = 1.0
    if dc is not None:
        X[rows, 20 + np.asarray(dc, dtype=np.int64)] = 1.0     # the carry MUST be an input, one-hot like the digits
    h = np.maximum(X @ p["W1"] + p["b1"], 0.0)
    z = h @ p["W2"] + p["b2"]
    return X, h, z, _softmax(z)


def multiply_by_digit(p, values, md):
    """One multiplicand times one multiplier digit, column by column. The carry is derived from the previous column's class."""
    values = np.asarray(values, dtype=np.int64)
    md = np.asarray(md, dtype=np.int64)
    width = max(len(str(int(v))) for v in values)
    carry = np.zeros(len(values), dtype=np.int64)
    out = np.zeros(len(values), dtype=np.int64)
    for c in range(width):
        da = ((values // (10 ** c)) % 10).astype(np.int64)
        _, _, _, probs = _column(p, da, md, carry)
        raw = probs.argmax(axis=1).astype(np.int64)            # d*m + carry, chosen as one class
        out = out + (raw % 10) * (10 ** c)
        carry = raw // 10
    out = out + carry * (10 ** width)
    return out


def multiply(p_add, p_mul, xs, ys):
    n = len(xs)
    total = np.zeros(n, dtype=np.int64)
    width_y = max(len(str(int(v))) for v in ys)
    for k in range(width_y):
        mdig = np.array([(int(v) // (10 ** k)) % 10 for v in ys], dtype=np.int64)
        for md_val in np.unique(mdig):
            mask = mdig == md_val
            partial = multiply_by_digit(p_mul, xs[mask], np.full(int(mask.sum()), md_val, dtype=np.int64))
            total[mask] = add_numbers(p_add, total[mask], partial * (10 ** k))
    return total


def loss_and_grads(p, values, md, widths):
    n = values.shape[0]
    max_w = int(max(widths))
    dcols = [((values // (10 ** c)) % 10).astype(np.int64) for c in range(max_w)]
    cache = []
    carry = np.zeros(n, dtype=np.int64)
    loss = 0.0
    eps = 1e-12
    rows = np.arange(n)
    for c in range(max_w):
        X, h, z, probs = _column(p, dcols[c], md, carry)         # carry fed in, true value (teacher forced)
        target = np.clip(dcols[c] * md + carry, 0, 90)          # the column sum, as a class
        loss += -np.log(probs[rows, target] + eps).mean()
        cache.append((X, h, z, probs, target))
        carry = target // 10
    dW1 = np.zeros_like(p["W1"]); db1 = np.zeros_like(p["b1"])
    dW2 = np.zeros_like(p["W2"]); db2 = np.zeros_like(p["b2"])
    for X, h, z, probs, target in cache:
        dz = probs.copy()
        dz[rows, target] -= 1.0
        dz /= n * len(cache)
        dW2 += h.T @ dz
        db2 += dz.sum(axis=0)
        dhp = (dz @ p["W2"].T) * (h > 0)
        dW1 += X.T @ dhp
        db1 += dhp.sum(axis=0)
    return loss / len(cache), {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}


def gradient_check(seed=13):
    rng = np.random.default_rng(seed)
    p = init_params(seed=seed, dtype=np.float64)
    values = rng.integers(10, 99, 16)
    md = rng.integers(1, 10, 16).astype(np.int64)
    widths = [len(str(int(v))) for v in values]
    _, grads = loss_and_grads(p, values, md, widths)
    worst_abs, worst_rel, worst = 0.0, 0.0, ""
    eps = 1e-6
    for name in ("W1", "b1", "W2", "b2"):
        allidx = list(np.ndindex(p[name].shape))
        take = allidx if p[name].size <= 40 else [allidx[i] for i in rng.choice(len(allidx), 40, replace=False)]
        for idx in take:
            o = p[name][idx]
            p[name][idx] = o + eps
            lp, _ = loss_and_grads(p, values, md, widths)
            p[name][idx] = o - eps
            lm, _ = loss_and_grads(p, values, md, widths)
            p[name][idx] = o
            num = (lp - lm) / (2 * eps)
            d = abs(num - grads[name][idx])
            worst_rel = max(worst_rel, d / max(1e-8, abs(num) + abs(grads[name][idx])))
            if d > worst_abs:
                worst_abs, worst = d, "%s%s" % (name, idx)
    ok = worst_abs < 1e-5
    print("GRADIENT CHECK  max_abs_err=%.3e  max_rel_err=%.3e  worst=%s  %s" % (worst_abs, worst_rel, worst, "PASS" if ok else "FAIL"))
    return ok


def train(steps=12000, lr=0.5, seed=0, log_every=4000):
    """Exhaustive supervision over the cell's entire input alphabet: every (digit, multiplier digit, carry) in 0..9 x 0..9 x 0..9."""
    p = init_params(seed=seed, dtype=np.float32)
    g = np.random.default_rng(seed + 9)
    grid_d = np.repeat(np.arange(10), 100)
    grid_m = np.tile(np.repeat(np.arange(10), 10), 10)
    grid_c = np.tile(np.arange(10), 100)
    for s in range(1, steps + 1):
        # one synthetic "number" per grid cell so the existing loss/grad path is reused unchanged: value = digit, multiplier digit =
        # m, and the carry is forced in by giving the value a prefix that produces exactly c. Simpler and exact: build the three
        # columns directly through _column, which is what the loss does internally.
        X, h, z, probs = _column(p, grid_d, grid_m, grid_c)
        target = grid_d * grid_m + grid_c
        rows = np.arange(len(target))
        loss = -np.log(probs[rows, target] + 1e-12).mean()
        dz = probs.copy(); dz[rows, target] -= 1.0; dz /= len(target)
        dW2 = h.T @ dz; db2 = dz.sum(axis=0)
        dhp = (dz @ p["W2"].T) * (h > 0)
        dW1 = X.T @ dhp; db1 = dhp.sum(axis=0)
        grads = {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}
        for k in p:
            p[k] -= lr * grads[k].astype(p[k].dtype)
        if s % log_every == 0:
            accs = []
            for w in (1, 2, 3):
                tv = g.integers(10 ** (w - 1) if w > 1 else 0, 10 ** w, 300)
                tm = g.integers(1, 10, 300).astype(np.int64)
                accs.append(100.0 * (multiply_by_digit(p, tv, tm) == tv * tm).mean())
            print("step %5d  loss %.6f  one-digit-multiply exact at 1-3 digits: %s" % (s, loss, " ".join("%.1f%%" % a for a in accs)))
    return p


if __name__ == "__main__":
    if not gradient_check():
        print("REFUSING TO TRAIN: gradient check failed")
        sys.exit(1)
    p_mul = train(int(sys.argv[1]) if len(sys.argv) > 1 else 12000)
    np.savez(os.path.join(ROOT, "lens", "runs", "calc_mul2.npz"), **p_mul)
    print("saved lens/runs/calc_mul2.npz")
    p_add = load_cell()
    rng = np.random.default_rng(20261127)
    ok_tot = n_tot = 0
    for w in (2, 3, 4):
        lo, hi = 10 ** (w - 1), 10 ** w - 1
        xs = rng.integers(lo, hi, 500)
        ys = rng.integers(lo, hi, 500)
        got = multiply(p_add, p_mul, xs, ys)
        ok = int((got == xs * ys).sum()); ok_tot += ok; n_tot += len(xs)
        print("  %dx%d-digit : %4d/%4d exact = %6.2f%%" % (w, w, ok, len(xs), 100.0 * ok / len(xs)))
        if ok < len(xs):
            for i in np.where(got != xs * ys)[0][:2]:
                print("      %d x %d -> said %d, true %d" % (xs[i], ys[i], got[i], xs[i] * ys[i]))
    acc = 100.0 * ok_tot / n_tot
    print("\nFINAL  composed: %d/%d = %.2f%%   [digit+carry version: 8.40%%]" % (ok_tot, n_tot, acc))
    print("FINAL  prediction >= 95.00%%  falsifier < 80.00%%  -> %s" % ("PREDICTION MET" if acc >= 95.0 else ("FALSIFIER FIRED" if acc < 80.0 else "IN BETWEEN, NO VERDICT")))
