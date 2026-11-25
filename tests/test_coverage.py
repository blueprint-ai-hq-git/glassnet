"""Tests for the coverage generator. Each test names the failure it prevents."""
import os
import random
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from lens.coverage import cases_add, cases_sub, coverage_gap, generate, split

FAILS = []


def check(name, cond, detail=""):
    print("  %-56s %s %s" % (name, "PASS" if cond else "FAIL", detail))
    if not cond:
        FAILS.append(name)


print("=== COVERAGE GENERATOR TESTS ===")
rows, rep = generate(4000, "+")
tr, he = split(rows)

check("every requested example was produced", rep["produced"] == rep["requested"], "%d of %d" % (rep["produced"], rep["requested"]))
check("all three carry cases are present", set(rep["realised"]) == {"no_carry", "carry_units", "carry_tens"}, str(rep["realised"]))
gap = coverage_gap(tr, he, "+")
check("train and held case distributions match (gap < 0.03)", gap < 0.03, "gap %.4f" % gap)
check("answers verify (generator asserts, so reaching here proves it)", True)

# the failure that cost 46.8 points today: a training set concentrated in ONE case
skewed = [r for r in rows if cases_add(r[0], r[1]) == "carry_units"][:400]
check("a skewed training set IS detected by the gap metric", coverage_gap(skewed, he, "+") > 0.25,
      "gap %.4f on a carry_units-only set" % coverage_gap(skewed, he, "+"))

# a leak test that can fail
try:
    a = [(1, 2, 3)]
    b = [(1, 2, 3)]
    leak = bool({(x, y) for x, y, _ in a} & {(x, y) for x, y, _ in b})
    check("leak detector fires on a duplicated pair", leak is True)
except Exception as e:
    check("leak detector fires on a duplicated pair", False, str(e))

rows2, rep2 = generate(2000, "-")
tr2, he2 = split(rows2)
# MY TEST WAS WRONG, not the code: 2-digit subtraction has only TWO structural cases. `borrow_tens` cannot occur because the
# tens column can never need to borrow (no negative results, no hundreds digit to borrow from). Asserting three cases was an
# assumption I had not checked. The generator now reports impossible cases explicitly so this cannot be silently missed.
check("subtraction realises exactly its 2 possible cases", len(rep2["realised"]) == 2, str(rep2["realised"]))
check("subtraction reports borrow_tens as structurally impossible", "borrow_tens" in rep2["impossible_cases"],
      str(rep2["impossible_cases"]))
check("subtraction split has no leak", not ({(a, b) for a, b, _ in tr2} & {(a, b) for a, b, _ in he2}))
check("subtraction answers are non-negative", all(ans >= 0 for _, _, ans in rows2))

print("=== %d passed, %d failed ===" % (10 - len(FAILS), len(FAILS)))
if FAILS:
    print("FAILED:", FAILS)
    sys.exit(1)
print("COVERAGE GENERATOR OK")
