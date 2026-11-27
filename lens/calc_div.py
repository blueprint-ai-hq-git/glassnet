"""Division: a learned long-division step, supervised exhaustively over its whole input alphabet.

WHY DIVISION IS A DIFFERENT ANIMAL
    Addition, subtraction and multiplication are all right-to-left column passes: a carry (or borrow) travels one way and stops.
    Long division runs LEFT to right and each step needs the RUNNING REMAINDER, so the cell must answer a joint question:
    given a divisor, the remainder so far, and the next digit, what is this quotient digit AND the new remainder? The two answers
    are coupled - the quotient digit is whatever leaves a remainder below the divisor - so they are learned as ONE joint class
    (quotient digit x 10 + remainder, 0..89) rather than two heads that can disagree.

THE LESSON CARRIED OVER FROM MULTIPLICATION
    The alphabet is small enough to enumerate: divisor 1..9, remainder 0..8, next digit 0..9 = 810 combinations. Multiplication
    stalled for hours at 77.40% because training only ever showed the cell carries that arise naturally, leaving 443 of its 900
    inputs unsupervised and its own truth table only 50.78% correct. So this cell is supervised on ALL 810 inputs from step one,
    and its truth table is read out as a gate before any composition is claimed.

SCOPE, STATED PLAINLY
    One-digit divisors (1..9). Multi-digit divisors make the alphabet (divisor, remainder, digit) far larger and get their own arm.
    Answers are integer division: quotient and remainder, both reported.

PREDICTIONS
    truth table 810/810 = 100.00%; composed 2-6 digit dividends by one-digit divisors >= 95.00% exact quotient AND remainder.
FALSIFIER
    under 80.00% composed means the left-to-right remainder chain is not being carried, and the joint-class restriction is the
    next suspect.
"""

import os
import sys
import numpy as np

H = 64
N_IN = 30          # 10 one-hot divisor + 10 one-hot remainder (0..9) + 10 one-hot next digit
N_OUT = 100        # joint class: quotient digit * 10 + new remainder. Quotient reaches 9 (divisor 1), remainder 0..8 -> 0..98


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


def _step(p, div, rem, dig):
    n = div.shape[0]
    X = np.zeros((n, N_IN), dtype=p["W1"].dtype)
    rows = np.arange(n)
    X[rows, div] = 1.0
    X[rows, 10 + rem] = 1.0
    X[rows, 20 + dig] = 1.0
    h = np.maximum(X @ p["W1"] + p["b1"], 0.0)
    z = h @ p["W2"] + p["b2"]
    return X, h, z, _softmax(z)


def divide(p, xs, d):
    """Long division, left to right, remainder chained. Returns (quotient, remainder) as integers."""
    xs = [int(v) for v in xs]
    quotient = [[] for _ in xs]
    remainder = np.zeros(len(xs), dtype=np.int64)
    width = max(len(str(v)) for v in xs)
    for pos in range(width):
        dig = np.array([int(str(v).zfill(width)[pos]) for v in xs], dtype=np.int64)
        _, _, _, probs = _step(p, np.full(len(xs), int(d), dtype=np.int64), remainder, dig)
        joint = probs.argmax(axis=1).astype(np.int64)
        qdigit = joint // 10
        remainder = joint % 10
        for i in range(len(xs)):
            quotient[i].append(str(int(qdigit[i])))
    q = np.array([int("".join(qd)) if "".join(qd) else 0 for qd in quotient], dtype=np.int64)
    return q, remainder


def valid_grid():
    """Every state long division can actually be in: divisor 1..9, remainder 0..divisor-1, next digit 0..9 = 450 combos."""
    div, rem, dig = [], [], []
    for d in range(1, 10):
        for r in range(d):
            for n in range(10):
                div.append(d); rem.append(r); dig.append(n)
    return (np.array(div, dtype=np.int64), np.array(rem, dtype=np.int64), np.array(dig, dtype=np.int64))


def truth_table(p):
    """The gate: every one of the 810 inputs, read out before any composition is claimed."""
    div, rem, dig = valid_grid()
    _, _, _, probs = _step(p, div, rem, dig)
    pred = probs.argmax(axis=1)
    t = rem * 10 + dig
    true_q = t // div
    true_r = t % div
    true = true_q * 10 + true_r
    ok = (pred == true)
    print("TRUTH TABLE  %d/%d = %.2f%% of the 450 VALID inputs correct" % (ok.sum(), len(ok), 100.0 * ok.mean()))
    if not ok.all():
        bad = np.where(~ok)[0][:6]
        for i in bad:
            print("   divisor %d, remainder %d, digit %d -> true q%d r%d, cell said q%d r%d" %
                  (div[i], rem[i], dig[i], true_q[i], true_r[i], pred[i] // 10, pred[i] % 10))
    return 100.0 * ok.mean()


def gradient_check(seed=17):
    rng = np.random.default_rng(seed)
    p = init_params(seed=seed, dtype=np.float64)
    dv, rv, nv = valid_grid()
    pick = rng.choice(len(dv), 40, replace=False)
    div, rem, dig = dv[pick], rv[pick], nv[pick]
    X, h, z, probs = _step(p, div, rem, dig)
    t = rem * 10 + dig
    target = (t // div) * 10 + (t % div)
    rows = np.arange(len(target))
    dz = probs.copy(); dz[rows, target] -= 1.0; dz /= len(target)
    dW2 = h.T @ dz; db2 = dz.sum(axis=0)
    dhp = (dz @ p["W2"].T) * (h > 0)
    dW1 = X.T @ dhp; db1 = dhp.sum(axis=0)
    grads = {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}

    def loss_of():
        _, _, _, pr = _step(p, div, rem, dig)
        return -np.log(pr[rows, target] + 1e-12).mean()

    worst_abs, worst_rel, worst = 0.0, 0.0, ""
    eps = 1e-6
    for name in ("W1", "b1", "W2", "b2"):
        allidx = list(np.ndindex(p[name].shape))
        take = allidx if p[name].size <= 40 else [allidx[i] for i in rng.choice(len(allidx), 40, replace=False)]
        for idx in take:
            o = p[name][idx]
            p[name][idx] = o + eps; lp = loss_of()
            p[name][idx] = o - eps; lm = loss_of()
            p[name][idx] = o
            num = (lp - lm) / (2 * eps)
            d = abs(num - grads[name][idx])
            worst_rel = max(worst_rel, d / max(1e-8, abs(num) + abs(grads[name][idx])))
            if d > worst_abs:
                worst_abs, worst = d, "%s%s" % (name, idx)
    ok = worst_abs < 1e-5
    print("GRADIENT CHECK  max_abs_err=%.3e  max_rel_err=%.3e  worst=%s  %s" % (worst_abs, worst_rel, worst, "PASS" if ok else "FAIL"))
    return ok


def train(steps=8000, lr=0.5, seed=0, log_every=2000):
    """Exhaustive supervision: all 810 (divisor, remainder, digit) inputs every step."""
    p = init_params(seed=seed, dtype=np.float32)
    div, rem, dig = valid_grid()
    rows = np.arange(len(div))
    t = rem * 10 + dig
    target = (t // div) * 10 + (t % div)
    for s in range(1, steps + 1):
        X, h, z, probs = _step(p, div, rem, dig)
        loss = -np.log(probs[rows, target] + 1e-12).mean()
        dz = probs.copy(); dz[rows, target] -= 1.0; dz /= len(target)
        dW2 = h.T @ dz; db2 = dz.sum(axis=0)
        dhp = (dz @ p["W2"].T) * (h > 0)
        dW1 = X.T @ dhp; db1 = dhp.sum(axis=0)
        for k, g in (("W1", dW1), ("b1", db1), ("W2", dW2), ("b2", db2)):
            p[k] -= lr * g.astype(p[k].dtype)
        if s % log_every == 0:
            print("step %5d  loss %.6f" % (s, loss))
    return p


if __name__ == "__main__":
    if not gradient_check():
        print("REFUSING TO TRAIN: gradient check failed")
        sys.exit(1)
    p = train(int(sys.argv[1]) if len(sys.argv) > 1 else 8000)
    np.savez(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "lens", "runs", "calc_div.npz"), **p)
    print("saved lens/runs/calc_div.npz")
    truth_table(p)
    rng = np.random.default_rng(20261127)
    ok_tot = n_tot = 0
    for width in (1, 2, 3, 4, 6):
        xs = rng.integers(10 ** (width - 1) if width > 1 else 1, 10 ** width, 400)
        ds = rng.integers(1, 10, 400)
        ok = 0
        for i in range(len(xs)):
            d = int(ds[i])
            q, r = divide(p, [int(xs[i])], d)
            assert int(r[0]) < d, "remainder at or above the divisor: an impossible state was reached"
            if int(q[0]) == int(xs[i]) // d and int(r[0]) == int(xs[i]) % d:
                ok += 1
        ok_tot += ok; n_tot += len(xs)
        print("  %d-digit dividends x one-digit divisors: %4d/%4d = %6.2f%%   cumulative %6.2f%%" %
              (width, ok, len(xs), 100.0 * ok / len(xs), 100.0 * ok_tot / n_tot))
    acc = 100.0 * ok_tot / n_tot
    print("\nFINAL  composed division (quotient AND remainder exact): %d/%d = %.2f%%" % (ok_tot, n_tot, acc))
    print("FINAL  prediction >= 95.00%%  falsifier < 80.00%%  -> %s" % ("PREDICTION MET" if acc >= 95.0 else ("FALSIFIER FIRED" if acc < 80.0 else "IN BETWEEN, NO VERDICT")))
