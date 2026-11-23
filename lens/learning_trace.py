"""HOW DID IT LEARN THE PATTERN?  The acquisition trace, not the accuracy number.

WHY THIS EXISTS (2026-11-23 07:25): the owner's standing requirement is that the project must never leave "how did it find that
pattern" unanswered. An accuracy curve does not answer it - it says WHAT the model can do, never HOW the ability arrived. So this
records the learning itself:

  1. Train once, checkpoint every 200 steps.
  2. At every checkpoint, score the SAME fixed benchmark split into behaviours a person recognises:
        no-carry additions | carry once | carry twice | any digit is 9 | an operand is zero
  3. Print the step at which each behaviour crosses 50% and 90%. The ORDER of acquisition is the answer to "how did it learn it":
     a model that learns the shape of the trace first and the carry last is learning a procedure in stages, not memorising sums.

The benchmark is generated ONCE with a fixed seed and reused at every checkpoint, so differences between rows are learning and not
luck. Nothing is trained on these items specifically.

PREDICTIONS, WRITTEN BEFORE THE RUN:
  P1 the no-carry behaviour is acquired BEFORE the carry behaviours (carries cross 90% later than no-carry).
  P2 the "digit 9" cases are acquired no earlier than plain carry cases (9 is where carries propagate furthest).
FALSIFIER: all five behaviours cross 50% within the same 200-step window -> the model acquires the whole procedure in one jump, and the
  honest statement is "it switched on at once" rather than a staged acquisition.
"""
import argparse
import os
import sys
import time

import numpy as np

ROOT = os.environ.get("GLASSNET_ROOT") or os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from lens.glass_lm import GlassLM, Momentum

N_DIG = 10
NOISE0 = 10
N_NOISE = 4
PAD = 20
V = PAD + 1
D = 3
IN_LEN = 2 * D + 1 + 1                 # a digits, gap, b digits, gap  (carryN convention)
# BUG FIXED (2026-11-23 07:33): TRACE was 2*D, which holds only D digits. Adding two D-digit numbers can produce D+1 digits
# (979 + 976 = 1955), so 33 of the 100 benchmark traces could not be rebuilt and the instrument was silently measuring truncation.
# The trace now carries D+1 digit columns, the last of which is the final carry.
TRACE = 2 * (D + 1)


def digit_list(x, n):
    return [int(c) for c in str(x).zfill(n)]


def trace(a, b, n):
    da, db = digit_list(a, n)[::-1], digit_list(b, n)[::-1]
    out = []
    carry = 0
    for k in range(n):
        s = da[k] + db[k] + carry
        out += [s % 10, carry]
        carry = s // 10
    out += [carry, 0]                      # the leading digit of a D+D sum
    return out


def rebuild(t):
    return sum(t[k] * (10 ** (k // 2)) for k in range(0, len(t), 2))   # digit column k//2, now D+1 of them


def encode(a, b, n):
    """Same layout as lens/carryN.py: a's digits, a gap, b's digits, a gap, padded with noise tokens."""
    da, db = digit_list(a, n), digit_list(b, n)
    toks = [NOISE0] * IN_LEN
    toks[0:n] = da
    toks[n + 1:2 * n + 1] = db
    return toks


def make_cases(n=150, seed=1234):
    """Five named behaviours, generated once and reused at every checkpoint."""
    rng = np.random.default_rng(seed)
    cases = {}

    def add(bucket, a, b):
        bucket.append((a, b))

    no_carry, carry1, carry2, nines, zeros = [], [], [], [], []
    while min(len(no_carry), len(carry1), len(carry2), len(nines), len(zeros)) < n:
        a = int(rng.integers(0, 10 ** D))
        b = int(rng.integers(0, 10 ** D))
        da, db = digit_list(a, D)[::-1], digit_list(b, D)[::-1]
        carries = 0
        c = 0
        for k in range(D):
            s = da[k] + db[k] + c
            c = s // 10
            carries += c
        if 9 in digit_list(a, D) + digit_list(b, D):
            if len(nines) < n:
                add(nines, a, b)
            continue
        if a == 0 or b == 0:
            if len(zeros) < n:
                add(zeros, a, b)
            continue
        if carries == 0 and len(no_carry) < n:
            add(no_carry, a, b)
        elif carries == 1 and len(carry1) < n:
            add(carry1, a, b)
        elif carries >= 2 and len(carry2) < n:
            add(carry2, a, b)
    return {"no-carry": no_carry, "carry once": carry1, "carry twice": carry2, "digit has 9": nines, "zero operand": zeros}


def score(lm, cases, n):
    out = {}
    for name, items in cases.items():
        ok = 0
        for a, b in items:
            ctx = encode(a, b, n)
            tr = trace(a, b, n)
            got = []
            for _ in range(len(tr)):
                logits, _ = lm.forward(np.array(ctx[-32:], dtype=np.int64)[None, :])
                nxt = int(np.argmax(logits[0, len(ctx[-32:]) - 1, :]))
                got.append(nxt)
                ctx.append(nxt)
            ok += int(rebuild(got) == a + b)
        out[name] = 100.0 * ok / len(items)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--every", type=int, default=200)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-eval", type=int, default=100)
    a = ap.parse_args()
    T = IN_LEN + TRACE
    rng = np.random.default_rng(a.seed)
    lm = GlassLM(V, d=a.d, layers=a.layers, n_heads=a.heads, d_mlp=2 * a.d, T=T, seed=a.seed, emb_rank=4)
    cases = make_cases(a.n_eval)
    print("=== HOW DID IT LEARN THE PATTERN? acquisition trace, %s ===" % time.strftime("%Y-%m-%d %H:%M:%S"))
    print("model: %s parameters | benchmark fixed once, %d items per behaviour, reused at every checkpoint"
          % (format(lm.n_params(), ","), a.n_eval))
    print()
    hdr = "  %6s  " % "step" + "  ".join("%12s" % k for k in cases)
    print(hdr)
    opt = Momentum(lm.p, lr=a.lr, momentum=0.9)
    history = []
    half, ninety = {}, {}
    t0 = time.time()
    for step in range(1, a.steps + 1):
        probs = []
        for _ in range(a.batch):
            aa = int(rng.integers(0, 10 ** D)); bb = int(rng.integers(0, 10 ** D))
            probs.append((aa, bb))
        n = len(probs)
        full = np.full((n, T + 1), PAD, dtype=np.int64)
        for i, (aa, bb) in enumerate(probs):
            inp = encode(aa, bb, D)
            tr = trace(aa, bb, D)
            full[i, :len(inp)] = inp
            full[i, len(inp):len(inp) + len(tr)] = tr
        x = full[:, :T]
        y = full[:, 1:T + 1].copy()
        m = np.zeros_like(y, dtype=bool)
        m[:, IN_LEN - 1:] = True
        y[~m] = -1
        loss, acc, grads = lm.loss_and_grads(x, y, unk=-1)
        opt.step(grads)
        if step % a.every == 0:
            sc = score(lm, cases, D)
            history.append((step, sc))
            print("  %6d  " % step + "  ".join("%11.1f%%" % sc[k] for k in cases), flush=True)
            for k, v in sc.items():
                if k not in half and v >= 50:
                    half[k] = step
                if k not in ninety and v >= 90:
                    ninety[k] = step
    print()
    print("RESULT step at which each behaviour first crossed 50% / 90%:")
    for k in cases:
        print("  %-14s 50%%: %-8s 90%%: %s" % (k, half.get(k, "never"), ninety.get(k, "never")))
    def order(d):
        got = [(v, k) for k, v in d.items()]
        return [k for _, k in sorted(got)]
    print()
    print("  acquisition order at 50%%: " + " -> ".join(order(half)) if half else "  nothing reached 50%")
    nc, c1, c2, nines = ninety.get("no-carry"), ninety.get("carry once"), ninety.get("carry twice"), ninety.get("digit has 9")
    p1 = (nc is not None) and (c1 is None or nc <= c1) and (c2 is None or nc <= c2)
    p2 = (nines is None) or (c1 is None) or (nines >= c1)
    spread = [v for v in half.values()]
    print()
    print("P1 no-carry acquired before the carry behaviours: %s" % ("MET" if p1 else "NOT MET"))
    print("P2 'digit has 9' no earlier than plain carry: %s" % ("MET" if p2 else "NOT MET"))
    # FALSIFIER CORRECTED (2026-11-23 07:40): this demanded that every behaviour cross at the SAME checkpoint, so the run that
    # crossed 50% at 1600 for four behaviours and 1800 for the fifth slipped through as "staged". A jump within one checkpoint window
    # is one jump. The real run: 50% at 1600 for four of five, 90% at 1800 for all five - a single transition, not stages.
    if spread and (max(spread) - min(spread)) <= a.every:
        print("FALSIFIER FIRED: every behaviour crossed inside the same checkpoint window - one jump, not a staged procedure.")
        print("OUTCOME: ACQUIRED_IN_ONE_JUMP")
    elif p1:
        print("FALSIFIER not fired.")
        print("OUTCOME: STAGED_ACQUISITION - the trace's shape is learned first and the carry last")
    else:
        print("FALSIFIER not fired but the order is not the predicted one.")
        print("OUTCOME: ORDER_NOT_PREDICTED")
    print("LEARNING-TRACE COMPLETE  (%.0fs)" % (time.time() - t0))


if __name__ == "__main__":
    main()
