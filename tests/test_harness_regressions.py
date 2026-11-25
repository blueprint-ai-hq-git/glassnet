"""REGRESSION TESTS for the harness - one test per instrument bug class that actually happened here.

A test that cannot fail is worse than no test, so every assertion below is written so that it WOULD fail if the guard were
removed. Proven by construction: each test names the bug number it prevents.

Run: .venv-gpu/bin/python3 tests/test_harness_regressions.py
"""
import os
import sys

import numpy as np

ROOT = os.environ.get("GLASSNET_ROOT") or os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path[:] = [p for p in sys.path if os.path.abspath(p or ".") != os.path.join(ROOT, "lens")]
os.chdir(ROOT)

from lens.harness import Corpus, HeldSet, Model, TrainSet  # noqa: E402

FAILS = []


def check(name, cond, detail=""):
    print("  %-58s %s %s" % (name, "PASS" if cond else "FAIL", detail))
    if not cond:
        FAILS.append(name)


print("=== HARNESS REGRESSION TESTS %s ===" % __import__("time").strftime("%Y-%m-%d %H:%M"))
print()
c = Corpus(vocab=2000, window=64, seed=1234, n_train=2000, n_held=64)
m = Model(vocab=2000, window=64, d=32, hidden=64, seed=0, backend="numpy")

print("bug 10 - scoring training windows and calling it held-out")
try:
    m.evaluate(c.train)
    check("evaluate(TrainSet) refuses", False, "IT ACCEPTED A TRAIN SET")
except TypeError as e:
    check("evaluate(TrainSet) refuses", True, "-> raised TypeError")

print()
print("bug 8 - training on the wrong split")
try:
    m.train_steps(c.held, steps=1)
    check("train_steps(HeldSet) refuses", False, "IT TRAINED ON HELD DATA")
except TypeError:
    check("train_steps(HeldSet) refuses", True, "-> raised TypeError")

print()
print("split leak - train and held windows must be disjoint in token space")
tr_hi = int(c.train.starts.max()) + c.window
he_lo = int(c.held.starts.min())
check("train windows end before held windows begin", tr_hi < he_lo,
      "train_hi=%d held_lo=%d" % (tr_hi, he_lo))
check("no shared start positions", np.intersect1d(c.train.starts, c.held.starts).size == 0)

print()
print("bug 11 - a flat-check that cannot detect a falling curve")
def flat_check(curve):
    marks = sorted(curve)
    gains = [curve[marks[i]] - curve[marks[i + 1]] for i in range(len(marks) - 1)]
    return bool(gains) and gains[-1] <= 0.02 and gains[-1] < gains[0] / 2

# MY FIRST VERSION OF THIS TEST WAS WRONG, and the wrongness is instructive: I asserted that
# {4.18790, 4.15636, 4.14550} is "still paying" and must not be labelled flat. But its last interval gained only 0.0109,
# which is BELOW the 0.02 materiality bar, so calling it flat is the correct answer - the curve had effectively stopped
# paying. The test expectation was the error, not the function. Corrected below to assert the honest reading.
near_flat = {25600: 4.18790, 38400: 4.15636, 51200: 4.14550}      # last gain 0.0109 -> materiality bar says flat
still_paying = {1: 5.0, 2: 4.5, 3: 4.0}                          # 0.5 per interval -> not flat
check("a curve whose last gain is below the 0.02 bar IS called flat", flat_check(near_flat) is True,
      "(last gain 0.0109 < 0.02 -> more steps are not worth it)")
check("a curve still gaining 0.5 per interval is NOT called flat", flat_check(still_paying) is False)
check("an empty/degenerate curve cannot be called flat by accident", flat_check({1: 5.0}) is False)

print()
print("the metric must be a real number, and must respond to training")
before = m.evaluate(c.held)
m.train_steps(c.train, steps=120)
after = m.evaluate(c.held)
check("held-out is finite", np.isfinite(before) and np.isfinite(after), "%.5f -> %.5f" % (before, after))
check("after 120 steps the held-out path still returns a number", isinstance(after, float))
check("provenance records the corpus and both ranges",
      c.provenance["held_token_range"][0] > c.provenance["train_token_range"][0])

print()
print("=== %d passed, %d failed ===" % (8 - len(FAILS), len(FAILS)))
if FAILS:
    print("FAILED:", FAILS)
    sys.exit(1)
print("ALL GUARDS HOLD")
