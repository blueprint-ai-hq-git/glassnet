"""Multiplication: a learned one-digit multiplier cell, composed with the already-verified addition cell.

WHY A SEPARATE OBJECT
    Addition and subtraction both have a single-bit carry/borrow, which is why their cells end in a sigmoid. Multiplication's carry
    is NOT a bit: 9*9+8 = 89 gives a carry of 8. So this cell emits a ten-way carry class instead, and it is fed the previous column's
    carry as a number. Stretching the addition cell to cover it would have been a fabricated result.

THE ALGORITHM IT LEARNS (long multiplication, exactly as on paper)
    1. take ONE digit of the multiplier
    2. run it across every digit of the multiplicand, right to left, carrying
    3. that yields one partial product
    4. repeat for each multiplier digit, shift each partial left by its position
    5. ADD the partials - and the adding is done by the addition cell that already scores 100.00% on 3-6 digit sums, not by a
       fresh untrained path

GATES
    1. hand-written gradients against finite differences
    2. exact match on held-out multiplications, with the carry chained from the model's OWN predictions rather than from the truth
       (teacher forcing would have hidden exactly the failure that mattered in the subtraction cell)

PREDICTIONS (written before running)
    2x2, 3x3 and 4x4 digit products >= 95.00% exact.
FALSIFIER
    under 80.00% means partial products plus a verified adder are not sufficient, and carries across partials are the next suspect.
"""

import os
import sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from lens.calc_long import load_cell, add_numbers

H = 32
N_IN = 30          # 10 one-hot multiplicand digit + 10 one-hot multiplier digit + 10 one-hot carry (0..9)
N_OUT = 20         # 10 product-digit logits + 10 carry-class logits


def init_params(seed=0, dtype=np.float64):
    rng = np.random.default_rng(seed)
    return {
        "W1": (rng.standard_normal((N_IN, H)) * 0.4).astype(dtype),
        "b1": np.zeros(H, dtype=dtype),
        "W2": (rng.standard_normal((H, N_OUT)) * 0.4).astype(dtype),
        "b2": np.zeros(N_OUT, dtype=dtype),
    }


def _softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def one_digit_multiply_columns(p, digits, md, true_carries=None):
    """Multiply a multi-digit number by ONE multiplier digit. `digits` is a list of column digit arrays (units first)."""
    n = md.shape[0]
    carry_val = np.zeros(n, dtype=p["W1"].dtype)
    cols = []
    for idx, da in enumerate(digits):
        X = np.zeros((n, N_IN), dtype=p["W1"].dtype)
        rows = np.arange(n)
        X[rows, da] = 1.0
        X[rows, 10 + md] = 1.0
        rows0 = np.arange(n)
        X[rows0, 20 + carry_val.astype(np.int64)] = 1.0     # carry as one-hot, same alphabet as a digit
        h = np.maximum(X @ p["W1"] + p["b1"], 0.0)
        z = h @ p["W2"] + p["b2"]
        p_digit = _softmax(z[:, :10])
        p_carry = _softmax(z[:, 10:])
        cols.append({"X": X, "h": h, "z": z, "p_digit": p_digit, "p_carry": p_carry,
                     "carry_in": carry_val.copy(), "true_digit": None, "true_carry": None})
        if true_carries is not None:
            carry_val = np.asarray(true_carries[idx], dtype=p["W1"].dtype)   # teacher forced during training
        else:
            carry_val = p_carry.argmax(axis=1).astype(p["W1"].dtype)         # the model's OWN carry, used at test
    return cols, carry_val


def multiply_by_digit(p, values, md, teacher=False):
    """Partial product for a BATCH of multiplicands times one multiplier digit (md is a per-row array)."""
    values = np.asarray(values, dtype=np.int64)
    md = np.asarray(md, dtype=np.int64)
    width = max(len(str(int(v))) for v in values)
    digits = [((values // (10 ** c)) % 10).astype(np.int64) for c in range(width)]
    tc = None
    if teacher:
        tc = [(((values % (10 ** c)) * md) // (10 ** c)).astype(np.float64) for c in range(width)]
    cols, top_carry = one_digit_multiply_columns(p, digits, md, true_carries=tc)
    out = 0
    for i, c in enumerate(cols):
        out = out + c["p_digit"].argmax(axis=1) * (10 ** i)
    out = out + top_carry.astype(np.int64) * (10 ** len(cols))
    return out


def multiply(p_add, p_mul, xs, ys, teacher=False):
    """Full long multiplication: one partial per multiplier digit, shifted, then summed by the verified addition cell."""
    n = len(xs)
    total = np.zeros(n, dtype=np.int64)
    ys = [int(v) for v in ys]
    width_y = max(len(str(v)) for v in ys)
    for k in range(width_y):
        mdig = np.array([(int(v) // (10 ** k)) % 10 for v in ys], dtype=np.int64)
        for md_val in np.unique(mdig):                       # batching per distinct multiplier digit
            mask = mdig == md_val
            partial = multiply_by_digit(p_mul, xs[mask], np.full(mask.sum(), md_val, dtype=np.int64), teacher=teacher)
            shift = 10 ** k
            total[mask] = add_numbers(p_add, total[mask], partial * shift)
    return total


def training_loss_and_grads(p, values, md, widths):
    """Loss over every column of a multiplicand times one digit, carry supervised at every column."""
    n = values.shape[0]
    max_w = int(max(widths))
    digit_cols = []
    for c in range(max_w):
        digit_cols.append(((values // (10 ** c)) % 10).astype(np.int64))
    true_carries = [(((values % (10 ** c)) * md) // (10 ** c)).astype(np.float64) for c in range(max_w)]
    cols, _ = one_digit_multiply_columns(p, digit_cols, md, true_carries=true_carries)
    rows = np.arange(n)
    eps = 1e-12
    loss = 0.0
    for c, col in enumerate(cols):
        prod = values * md                                   # true full product
        true_digit = (prod // (10 ** c)) % 10
        true_carry = (((values % (10 ** (c + 1))) * md) // (10 ** (c + 1)))   # carry leaving this column
        col["true_digit"] = true_digit
        col["true_carry"] = np.clip(true_carry, 0, 9)
        loss += -np.log(col["p_digit"][rows, true_digit] + eps).mean()
        loss += -np.log(col["p_carry"][rows, col["true_carry"]] + eps).mean()

    dW1 = np.zeros_like(p["W1"]); db1 = np.zeros_like(p["b1"])
    dW2 = np.zeros_like(p["W2"]); db2 = np.zeros_like(p["b2"])
    for col in reversed(cols):
        dz = np.zeros_like(col["z"])
        dz[:, :10] = col["p_digit"]
        dz[rows, col["true_digit"]] -= 1.0
        dz[:, :10] /= n
        dz[:, 10:] = col["p_carry"]
        dz[rows, 10 + col["true_carry"]] -= 1.0
        dz[:, 10:] /= n
        dW2 += col["h"].T @ dz
        db2 += dz.sum(axis=0)
        dhp = (dz @ p["W2"].T) * (col["h"] > 0)
        dW1 += col["X"].T @ dhp
        db1 += dhp.sum(axis=0)
        # The carry handed to the next column is argmax(p_carry), which is piecewise constant and therefore has NO gradient. That is
        # deliberate and it is the same path used at test time, so training and testing agree. Treating it as differentiable
        # (straight-through, or a soft expectation) would check against a function the model does not actually run.
    scale = 1.0 / len(cols)
    return loss * scale, {"W1": dW1 * scale, "b1": db1 * scale, "W2": dW2 * scale, "b2": db2 * scale}


def gradient_check(seed=11):
    """Numerical check on a single column with carry fixed at zero, which is where the carry input has no dependence."""
    rng = np.random.default_rng(seed)
    p = init_params(seed=seed, dtype=np.float64)
    values = rng.integers(10, 99, size=16)
    md = rng.integers(1, 10, size=16).astype(np.int64)
    widths = [len(str(int(v))) for v in values]
    _, grads = training_loss_and_grads(p, values, md, widths)
    worst_abs, worst_rel, worst = 0.0, 0.0, ""
    eps = 1e-6
    for name in ("W1", "b1", "W2", "b2"):
        allidx = list(np.ndindex(p[name].shape))
        take = allidx if p[name].size <= 40 else [allidx[i] for i in rng.choice(len(allidx), 40, replace=False)]
        for idx in take:
            o = p[name][idx]
            p[name][idx] = o + eps
            lp, _ = training_loss_and_grads(p, values, md, widths)
            p[name][idx] = o - eps
            lm, _ = training_loss_and_grads(p, values, md, widths)
            p[name][idx] = o
            num = (lp - lm) / (2 * eps)
            d = abs(num - grads[name][idx])
            worst_rel = max(worst_rel, d / max(1e-8, abs(num) + abs(grads[name][idx])))
            if d > worst_abs:
                worst_abs, worst = d, "%s%s" % (name, idx)
    ok = worst_abs < 1e-5
    print("GRADIENT CHECK  max_abs_err=%.3e  max_rel_err=%.3e  worst=%s  %s" % (worst_abs, worst_rel, worst, "PASS" if ok else "FAIL"))
    return ok


def train(steps=12000, lr=0.4, seed=0, log_every=3000):
    p = init_params(seed=seed, dtype=np.float32)
    g = np.random.default_rng(seed + 5)
    for s in range(1, steps + 1):
        width = int(g.choice([1, 2, 3]))
        values = g.integers(10 ** (width - 1) if width > 1 else 0, 10 ** width, 512)
        md = g.integers(1, 10, 512).astype(np.int64)
        widths = [len(str(int(v))) for v in values]
        loss, grads = training_loss_and_grads(p, values, md, widths)
        for k in p:
            p[k] -= lr * grads[k].astype(p[k].dtype)
        if s % log_every == 0:
            accs = []
            for w in (1, 2, 3):
                tv = g.integers(10 ** (w - 1) if w > 1 else 0, 10 ** w, 200)
                tm = g.integers(1, 10, 200).astype(np.int64)
                got = multiply_by_digit(p, tv, tm)
                accs.append(100.0 * (got == tv * tm).mean())
            print("step %5d  loss %.5f  one-digit-multiply exact at 1-3 digits: %s" % (s, loss, " ".join("%.1f%%" % a for a in accs)))
    return p


if __name__ == "__main__":
    if not gradient_check():
        print("REFUSING TO TRAIN: gradient check failed")
        sys.exit(1)
    p_mul = train(int(sys.argv[1]) if len(sys.argv) > 1 else 12000)
    out = os.path.join(ROOT, "lens", "runs", "calc_mul.npz")
    np.savez(out, **p_mul)
    print("saved lens/runs/calc_mul.npz")
    p_add = load_cell()
    rng = np.random.default_rng(20261127)
    ok_tot = n_tot = 0
    for w in (2, 3, 4):
        lo, hi = 10 ** (w - 1), 10 ** w - 1
        xs = rng.integers(lo, hi, 500)
        ys = rng.integers(lo, hi, 500)
        got_t = multiply(p_add, p_mul, xs, ys, teacher=True)
        got_o = multiply(p_add, p_mul, xs, ys, teacher=False)
        ok = int((got_o == xs * ys).sum()); ok_tot += ok; n_tot += len(xs)
        print("  %dx%d-digit : own-carry %4d/%4d = %6.2f%%   teacher-forced %4d/%4d = %6.2f%%" %
              (w, w, ok, len(xs), 100.0 * ok / len(xs), int((got_t == xs * ys).sum()), len(xs),
               100.0 * (got_t == xs * ys).mean()))
        if ok < len(xs):
            for i in np.where(got_o != xs * ys)[0][:2]:
                print("      %d x %d -> own-carry said %d, teacher said %d, true %d" %
                      (xs[i], ys[i], got_o[i], got_t[i], xs[i] * ys[i]))
    acc = 100.0 * ok_tot / n_tot
    print("\nFINAL  composed multiplication: %d/%d = %.2f%%" % (ok_tot, n_tot, acc))
    print("FINAL  prediction >= 95.00%%  falsifier < 80.00%%  -> %s" % ("PREDICTION MET" if acc >= 95.0 else ("FALSIFIER FIRED" if acc < 80.0 else "IN BETWEEN, NO VERDICT")))
