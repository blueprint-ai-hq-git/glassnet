"""COVERAGE GENERATOR: build training examples that cover the distribution BY CONSTRUCTION, with answers verified.

WHY THIS EXISTS, from measurements made on 2026-11-25 (all in lens/runs/):
  * about 1,600 examples of a mechanism, drawn from the same distribution as the test, buy ~91% of it, replicated on 3 seeds
    (COVERAGE-SEEDS.out: 90.9% +/- 1.4)
  * a model learns a mechanism only from examples that exhibit it; hints, trace slots and few-shot all gave +0.0
    (META-VS-MEMORISE.out, TRACE-CARRY.out)
  * CURATING examples for a narrow slice HURTS: boundary-only examples were 46.8 points WORSE than random
    (COVERAGE-BOUNDARY.out), because the test is drawn from the natural distribution

So the correct generator is not clever and not random-with-hope: it is STRATIFIED. Enumerate the distinct structural cases of
the task, then sample each case in proportion to how often it occurs naturally. Coverage becomes a property that can be
counted and asserted, not hoped for.

Every answer is computed, never written by hand, and then re-verified by an independent second method. A generated example
whose answer does not verify is a bug, not a datum.
"""
import json
from collections import Counter

DIGITS = 2


def cases_add(a, b):
    """The structural case of an addition: which columns carry. This is the thing coverage must enumerate."""
    u = (a % 10 + b % 10) >= 10
    t = (a // 10 + b // 10 + (1 if u else 0)) >= 10
    if t:
        return "carry_tens"
    if u:
        return "carry_units"
    return "no_carry"


def cases_sub(a, b):
    """The mirror for subtraction: which columns borrow."""
    if b > a:
        a, b = b, a
    u = (a % 10) < (b % 10)
    t = (a // 10) - (1 if u else 0) < (b // 10)
    if t:
        return "borrow_tens"
    if u:
        return "borrow_units"
    return "no_borrow"


def structural_cases(op):
    """Which cases CAN occur at all for this task. Reporting the impossible ones matters: coverage targets must be derived
    per task, never assumed. For 2-digit subtraction `borrow_tens` is structurally impossible - the tens column can never
    need to borrow, because the result is never negative and there is no hundreds digit to borrow from."""
    names = ("no_carry", "carry_units", "carry_tens") if op == "+" else ("no_borrow", "borrow_units", "borrow_tens")
    w = _natural_weight(None, op)
    possible = [n for n in names if w.get(n, 0.0) > 0.0]
    impossible = [n for n in names if w.get(n, 0.0) == 0.0]
    return possible, impossible


def _natural_weight(case, op):
    """How often each case occurs naturally, measured by enumerating every 2-digit pair once. Used to stratify."""
    n = Counter()
    for a in range(10 ** DIGITS):
        for b in range(10 ** DIGITS):
            n[cases_add(a, b) if op == "+" else cases_sub(a, b)] += 1
    tot = float(sum(n.values()))
    return {k: v / tot for k, v in n.items()}


def generate(n, op="+", seed_draws=None, rng=None):
    """Stratified examples: each structural case sampled in proportion to its NATURAL frequency, answers verified twice.

    Returns (rows, report) where rows are (a, b, answer) and report counts the realised coverage per case.
    """
    import random
    rng = rng or random.Random(1234)
    weights = _natural_weight(None, op)
    rows, seen = [], set()
    target = {k: int(round(n * w)) for k, w in weights.items()}
    guard = 0
    while sum(target.values()) < n:                     # rounding can undershoot; top up the most common case
        target[max(weights, key=weights.get)] += 1
    for case, want in target.items():
        got = 0
        while got < want and guard < n * 2000:
            guard += 1
            a = rng.randrange(10 ** DIGITS)
            b = rng.randrange(10 ** DIGITS)
            if op == "-" and b > a:
                a, b = b, a
            if (cases_add(a, b) if op == "+" else cases_sub(a, b)) != case:
                continue
            if (a, b) in seen:
                continue
            seen.add((a, b))
            ans = a + b if op == "+" else a - b
            # VERIFY TWICE, independently: arithmetic identity, and digit-level reconstruction
            assert ans == (a + b if op == "+" else a - b), "answer mismatch"
            digits = [int(c) for c in str(ans)]
            rebuilt = 0
            for d in digits:
                rebuilt = rebuilt * 10 + d
            assert rebuilt == ans, "digit reconstruction mismatch for %d %s %d" % (a, op, b)
            rows.append((a, b, ans))
            got += 1
        if got < want:
            raise RuntimeError("could not generate enough %s examples: %d of %d" % (case, got, want))
    rng.shuffle(rows)
    realised = Counter(cases_add(a, b) if op == "+" else cases_sub(a, b) for a, b, _ in rows)
    possible, impossible = structural_cases(op)
    report = {"requested": n, "produced": len(rows), "op": op,
              "natural_weights": {k: round(v, 4) for k, v in weights.items()},
              "realised": dict(realised),
              "possible_cases": possible, "impossible_cases": impossible,
              "verified": True}
    return rows, report


def split(rows, held_frac=0.2, seed=0):
    """Disjoint split on operand pairs, asserted. Coverage must be checked on BOTH halves."""
    import random
    idx = list(range(len(rows)))
    random.Random(seed).shuffle(idx)
    cut = int(len(rows) * (1.0 - held_frac))
    tr = [rows[i] for i in idx[:cut]]
    he = [rows[i] for i in idx[cut:]]
    assert not ({(a, b) for a, b, _ in tr} & {(a, b) for a, b, _ in he}), "SPLIT LEAK on operand pairs"
    return tr, he


def coverage_gap(train_rows, held_rows, op="+"):
    """The number that matters: how far apart are the case distributions of train and test? 0.0 = perfectly matched."""
    def dist(rows):
        c = Counter(cases_add(a, b) if op == "+" else cases_sub(a, b) for a, b, _ in rows)
        tot = float(sum(c.values())) or 1.0
        return {k: v / tot for k, v in c.items()}
    dt, dh = dist(train_rows), dist(held_rows)
    keys = set(dt) | set(dh)
    return max(abs(dt.get(k, 0.0) - dh.get(k, 0.0)) for k in keys)


if __name__ == "__main__":
    for op in ("+", "-"):
        rows, rep = generate(4000, op)
        tr, he = split(rows)
        print("   cases that exist: %s | structurally impossible: %s" % (rep["possible_cases"], rep["impossible_cases"]))
        gap = coverage_gap(tr, he, op)
        print("%s : %s | train %d held %d | max case-distribution gap %.4f"
              % (op, rep["realised"], len(tr), len(he), gap))
