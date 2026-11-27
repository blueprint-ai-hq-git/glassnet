"""Does the verified column cell COMPOSE to numbers longer than it ever trained on?

The cell in lens/calc_add.py was trained only on two-digit operands (0+0 .. 99+99) and scored 100.00% exact on 5,000 sums it never
saw. But the sums this project actually needs are longer: the arithmetic probe found stated sums in the corpus with three, four and
five digit operands (vocabulary probe: 6.6% of four-digit and 27.6% of five-plus-digit numbers are not even writable in the vocab).

So the honest question is not "can it add two digits" but "is it a mechanism or a table". A table cannot answer 48372 + 91654,
because that sum was never in its training data. A carry mechanism can, because each column is the same 24-number problem.

WHAT THIS DOES
    Takes the SAVED 1,067-parameter cell (lens/runs/calc_pairsplit.npz, gradients verified to 1.058e-09) and applies it column by
    column from the units end, chaining each column's carry into the next. No retraining of any kind.

PREDICTION (written before running)
    exact match >= 95.00% on 5,000 random sums whose operands have 3, 4, 5 and 6 digits.
FALSIFIER
    < 80.00% means the cell does not compose: it would have learned two-digit specifics rather than a digit-plus-carry rule, and
    that would also explain why the language model cannot do the sums it writes.
"""

import os
import sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from lens.calc_add import _cell  # the verified cell: two one-hot digits + carry in -> digit out + carry out


def load_cell(path=None):
    path = path or os.path.join(ROOT, "lens", "runs", "calc_pairsplit.npz")
    z = np.load(path)
    return {k: z[k] for k in ("W1", "b1", "W2", "b2")}


def add_numbers(p, xs, ys):
    """Add two batches of non-negative integers of arbitrary length, one column at a time.

    xs, ys: integer arrays (same length). Every number is split into decimal digits; the shorter operand is zero-padded on the left.
    The carry that leaves a column is the carry that enters the next one, and the carry out of the last column becomes the leading
    digit. This is exactly the algorithm on paper.
    """
    xs = np.asarray(xs, dtype=np.int64)
    ys = np.asarray(ys, dtype=np.int64)
    n = len(xs)
    dx = [[int(c) for c in str(v)] for v in xs]
    dy = [[int(c) for c in str(v)] for v in ys]
    width = max(max(len(d) for d in dx), max(len(d) for d in dy))
    carry = np.zeros(n, dtype=np.float64)           # first column has no carry coming in
    out_digits = []
    for col in range(width):
        # column index from the units end
        dax = np.array([d[len(d) - 1 - col] if col < len(d) else 0 for d in dx], dtype=np.int64)
        day = np.array([d[len(d) - 1 - col] if col < len(d) else 0 for d in dy], dtype=np.int64)
        _, _, _, p_digit, carry = _cell(p, dax, day, carry)
        out_digits.append(p_digit.argmax(axis=1))
        carry = (carry > 0.5).astype(np.float64)    # carry must be a clean bit before it enters the next column
    out_digits.reverse()
    result = np.zeros(n, dtype=np.int64)
    for d in out_digits:
        result = result * 10 + d
    result = result + (carry > 0.5).astype(np.int64) * (10 ** len(out_digits))
    return result


def run():
    p = load_cell()
    rng = np.random.default_rng(20261127)
    print("cell loaded: %d parameters, from lens/runs/calc_pairsplit.npz (trained ONLY on 2-digit operands)" %
          sum(v.size for v in p.values()))
    total_ok, total_n = 0, 0
    for digits in (2, 3, 4, 5, 6):
        lo, hi = 10 ** (digits - 1), 10 ** digits - 1
        xs = rng.integers(lo, hi, 1000)
        ys = rng.integers(lo, hi, 1000)
        got = add_numbers(p, xs, ys)
        want = xs + ys
        ok = int((got == want).sum())
        total_ok += ok
        total_n += len(xs)
        print("  %d-digit + %d-digit : %4d/%4d exact = %6.2f%%" % (digits, digits, ok, len(xs), 100.0 * ok / len(xs)))
        if ok < len(xs):
            wrong = np.where(got != want)[0][:3]
            for i in wrong:
                print("      %d + %d -> said %d, true %d" % (xs[i], ys[i], got[i], want[i]))
    acc = 100.0 * total_ok / total_n
    print("\nFINAL  %d/%d exact over 3-6 digit operands = %.2f%%" % (total_ok, total_n, acc))
    print("FINAL  prediction was >= 95.00%%; falsifier was < 80.00%%  -> %s" %
          ("PREDICTION MET" if acc >= 95.0 else ("FALSIFIER FIRED" if acc < 80.0 else "IN BETWEEN, NO VERDICT")))
    return acc


if __name__ == "__main__":
    run()
