"""Diagnostic for the multiplication cell: is it failing on carries, or failing everywhere?

The pre-registered question from the last wake: split the cell's per-column accuracy by whether a carry actually happens in that
column. Two outcomes, and they point at different fixes:

    no-carry columns near 100%, carry columns near 0  -> the cell learned the trivial table and the carry path needs supervision
    both poor                                         -> the cell is under-capacity and H=32 has to go up

This script only measures. It trains nothing.
"""

import os
import sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from lens.calc_mul import init_params, one_digit_multiply_columns

z = np.load(os.path.join(ROOT, "lens", "runs", "calc_mul.npz"))
p = {k: z[k] for k in ("W1", "b1", "W2", "b2")}
print("loaded lens/runs/calc_mul.npz  (%d parameters)" % sum(v.size for v in p.values()))

rng = np.random.default_rng(4242)

for width in (1, 2, 3):
    values = rng.integers(10 ** (width - 1) if width > 1 else 0, 10 ** width, 4000)
    md = rng.integers(1, 10, 4000).astype(np.int64)
    digits = [((values // (10 ** c)) % 10).astype(np.int64) for c in range(width)]
    cols, _ = one_digit_multiply_columns(p, digits, md)

    buckets = {"carry_in 0 and sum < 10": [0, 0],
               "carry_in 0 and sum >= 10": [0, 0],
               "carry_in > 0 and sum < 10": [0, 0],
               "carry_in > 0 and sum >= 10": [0, 0]}
    for c, col in enumerate(cols):
        d = digits[c]
        true_digit = (((values % (10 ** (c + 1))) * md) // (10 ** c)) % 10
        carry_in = ((values % (10 ** c)) * md) // (10 ** c)
        raw = d * md + carry_in
        correct = (col["p_digit"].argmax(axis=1) == true_digit)
        m = (carry_in == 0) & (raw < 10);   buckets["carry_in 0 and sum < 10"][0] += int(correct[m].sum());  buckets["carry_in 0 and sum < 10"][1] += int(m.sum())
        m = (carry_in == 0) & (raw >= 10);  buckets["carry_in 0 and sum >= 10"][0] += int(correct[m].sum()); buckets["carry_in 0 and sum >= 10"][1] += int(m.sum())
        m = (carry_in > 0) & (raw < 10);    buckets["carry_in > 0 and sum < 10"][0] += int(correct[m].sum());  buckets["carry_in > 0 and sum < 10"][1] += int(m.sum())
        m = (carry_in > 0) & (raw >= 10);   buckets["carry_in > 0 and sum >= 10"][0] += int(correct[m].sum()); buckets["carry_in > 0 and sum >= 10"][1] += int(m.sum())

    print("\n%d-digit multiplicand, one digit multiplier:" % width)
    for k, (ok, n) in buckets.items():
        if n:
            print("   %-38s %5d/%5d = %6.2f%%" % (k, ok, n, 100.0 * ok / n))
        else:
            print("   %-38s  no cases" % k)
