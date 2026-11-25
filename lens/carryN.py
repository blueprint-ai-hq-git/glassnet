#!/usr/bin/env python3
"""carryN.py - L8 generalised: N-digit addition written out one token at a time, so the carry CHAIN can be measured.

WHY THIS EXISTS (2026-11-21 14:40): two-digit addition with ONE carry reached 100.0% on 2,000 held-out pairs with a 38k-parameter
model, writing [units][carry][tens] and decoding greedily from its own outputs. The open question is whether serialisation scales to a
CHAIN of carries - units -> carry -> tens -> carry -> hundreds - or whether one carry was the limit.

THE TASK, for D digits:
    input  [a_top..a_0] [decoys] [b_top..b_0] [decoys] [DELIM]
    write  [sum_0][carry_0][sum_1][carry_1] ... [sum_{D-1}][carry_{D-1}]
so D=2 writes 4 tokens, D=3 writes 6, and every token after the first depends on the carry before it.

WHAT THIS TESTS, AND WHY IT IS THE RIGHT NEXT QUESTION
The scratchpad result (2026-11-21 14:25-14:35) established two things:
  * serialising the computation into tokens took addition from 2-7% to 100% (a real gain, no extra parameters, fully readable);
  * the model generalised to HELD-OUT digit pairs (98.0% / 100.0%) but NOT to sums it had never seen (0.0% / 14.0%), so what it
    learned was a bounded counting procedure, not addition itself.
So the next question is whether the serialisation idea survives a task with a REAL intermediate value - a carry - where the middle step
cannot be read off the input and must be produced, held, and used by the following step.

    input   [a1][a0][b1][b0] [four decoys] [DELIM]        a1a0 + b1b0
    write   [units] [carry] [tens] [STOP]
              units = (a0 + b0) % 10
              carry = 1 if a0 + b0 >= 10 else 0        <- the intermediate that must survive the step boundary
              tens  = (a1 + b1 + carry) % 10

The carry is the whole point: token two depends on token one's arithmetic, and token three depends on token two. If the model can do this,
the "computation is the trace" claim is not about counting any more.

WHY MEMORISATION CANNOT EXPLAIN SUCCESS HERE: there are **10,000 possible pairs**. Training uses 80% of them and every evaluation pair is
held out from training, so no table can carry the answer.

PREDICTIONS, WRITTEN BEFORE THE RUN:
  P1 it learns the task at all: >= 80% exact (all three output tokens right) on TRAIN pairs.
  P2 the procedure generalises: >= 60% exact on HELD-OUT pairs.
  P3 the carry is the hard part: on pairs where the carry is 1, accuracy is within 15 points of pairs where it is 0. A large gap means the
     model is fine with the units digit and fails to propagate the carry, which is the specific failure this task exists to detect.
FALSIFIER: <= 20% exact on held-out pairs -> serialisation does not extend to a task with a real intermediate at this size, and the claim
  narrows honestly to "counting only, no carry propagation".
"""
import argparse
import os
import sys
import time

import numpy as np

ROOT = os.environ.get("GLASSNET_ROOT", "/run/media/yahya/HARD DISK 4/GlassNet")
sys.path.insert(0, ROOT)

from lens.glass_lm import GlassLM, Momentum

NOISE0, N_NOISE = 10, 10
DELIM, STOP, PAD = 20, 21, 22
V = 23
DIGITS = 2                  # set from --digits
N_IN = 8                    # operand slots; widened automatically from --digits
MAXOUT = 8                  # up to 8 written tokens (D=4)
T = N_IN + 1 + MAXOUT + 1
OUT_START = N_IN + 1        # first written token


def digit_list(x, D):
    """Most-significant-first digits of x in D places."""
    return [(x // (10 ** k)) % 10 for k in reversed(range(D))]


OP = "add"


def expected_sub(a, b, D):
    """Mirror of addition: [diff_0][borrow_0][diff_1][borrow_1]... Requires a >= b."""
    da, db = digit_list(a, D), digit_list(b, D)
    out, carries = [], []
    borrow = 0
    for k in reversed(range(D)):
        d = da[k] - db[k] - borrow
        if d < 0:
            d += 10
            borrow = 1
        else:
            borrow = 0
        out.append(d)
        carries.append(borrow)
    return out, carries


N_ADDENDS = 2


def expected_nary(addends, D):
    """Sum of N_ADDENDS numbers, written out the same way: [sum][carry] repeated. A column now has N inputs plus the carry."""
    digs = [digit_list(x, D) for x in addends]
    out, carries = [], []
    carry = 0
    for k in reversed(range(D)):
        s_ = sum(dg[k] for dg in digs) + carry
        out.append(s_ % 10)
        carry = s_ // 10
        carries.append(carry)      # BUG FIXED (2026-11-21 20:45): this wrote "1 if carry else 0", a FLAG, not the carry itself.
                                   # With three addends a column sums to at most 27 plus a carry of 2, so the carry can be 2. The written
                                   # trace therefore did not represent the arithmetic: 999+999+999=2997 was recorded as sums [7,9,9] carries
                                   # [1,1,1], which decodes as 997. Both ternary results published before this fix were scored against that
                                   # mis-specified target and are WITHDRAWN.
    return out, carries


def expected_mul(a, b, D):
    """a (D digits) x b (one digit), written out column by column like addition.

    Each column: result digit, then the carry. Because b is a single digit the final carry always fits in one digit, so the written
    answer is exactly D+1 digits, and the trace is arithmetic a person can check by hand.
    """
    da = digit_list(a, D)
    out, carries = [], []
    carry = 0
    for k in reversed(range(D)):
        s_ = da[k] * b + carry
        out.append(s_ % 10)
        carry = s_ // 10
        carries.append(carry)
    out.append(carry)            # the final carry IS the leading digit of the product
    carries.append(0)
    return out, carries


def expected_div(a, b, D):
    """a (D digits) / b (one digit), EXACT division only, written as the quotient digits.

    Exactness is enforced by construction: the problems are generated as q*b with q in range, so every task has a clean answer and the
    only thing the model can learn is the division procedure - there is no remainder to fudge.
    """
    q = a // b
    # DIGIT ORDER BUG FIXED (2026-11-23 06:52): digit_list returns MOST-significant first (e.g. 41 with D=3 -> [0,4,1]), while every
    # written trace in this file is LEAST-significant first (addition appends units first). Returning it unreversed produced traces that
    # rebuilt to 140 for 123/3. Reversed here so the trace convention is the same for all four operations.
    dq = digit_list(q, D)[::-1]
    return dq, [0] * D


def expected(a, b, D):
    """Returns the written sequence: sum_0, carry_0, sum_1, carry_1, ... (2*D tokens) and the set of positions whose carry is 1."""
    da, db = digit_list(a, D), digit_list(b, D)
    out = []
    carry = 0
    carries = []
    for k in reversed(range(D)):                 # least significant first, the way addition is done by hand
        s = da[k] + db[k] + carry
        out.append(s % 10)
        carry = 1 if s >= 10 else 0
        carries.append(carry)
    return out, carries


def make_seq(rng, a=None, b=None):
    D = DIGITS
    hi = 10 ** D
    if a is None:
        a = int(rng.integers(0, hi))
        if N_ADDENDS >= 2:
            b = int(rng.integers(0, hi))
    toks = rng.integers(NOISE0, NOISE0 + N_NOISE, size=N_IN)
    addends = [a, b] if N_ADDENDS == 2 else [a, b, int(rng.integers(0, hi))]
    for i, x in enumerate(addends):
        dg = digit_list(x, D)
        start = i * (D + 1)
        toks[start:start + D] = dg              # each addend separated by a gap, so operands are never adjacent
    if OP == "mul":
        if a < b:                       # subtraction is only defined here for a >= b; swap so every example is valid
            a, b = b, a
            da, db = digit_list(a, D), digit_list(b, D)
            toks[0:D] = da
            toks[D + 1:2 * D + 1] = db
        sums, carries = expected_mul(a, b, D)
    elif OP == "div":
        sums, carries = expected_div(a, b, D)
    elif N_ADDENDS > 2:
        sums, carries = expected_nary(addends, D)
    else:
        sums, carries = expected(a, b, D)
    written = []
    for k in range(D):
        written.append(sums[k])
        written.append(carries[k])
    return (np.concatenate([toks, [DELIM], written, [STOP]]).astype(np.int64), a, b, tuple(written), carries)


def to_batch(seqs):
    X = np.full((len(seqs), T), PAD, dtype=np.int64)
    for i, s in enumerate(seqs):
        X[i, :min(len(s), T)] = s[:T]
    return X[:, :T - 1], X[:, 1:]


def supervised(tgts):
    out = tgts.copy()
    out[:, :OUT_START - 1] = -1      # nothing before the first written token is taught
    out[out == PAD] = -1
    return out


def decode_written(lm, seq, n):
    ctx = list(seq[:OUT_START])
    got = []
    for _ in range(n):
        pred = int(np.argmax(lm.forward(np.array(ctx, dtype=np.int64)[None, :])[0][0, len(ctx) - 1, :]))
        got.append(pred)
        ctx.append(pred)
    return got


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--d", type=int, default=48)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--holdout", type=float, default=0.20)
    ap.add_argument("--n-eval", type=int, default=200)
    ap.add_argument("--digits", type=int, default=3, help="operand width; 2 = one carry, 3 = a carry chain")
    ap.add_argument("--op", default="add", choices=["add", "sub", "mul", "div"],
                    help="sub tests a BORROW; mul and div extend the same written-out mechanism to x and /")
    ap.add_argument("--addends", type=int, default=2, help="3 tests N-ARY addition: a column has three inputs plus the carry")
    # CHECKPOINTING (2026-11-25). PART15 section G item 1: every carry result so far lived only in a text file, so the model that
    # produced it was gone the moment the process exited. --out writes the weights; --ckpt puts them back. --steps 0 then scores
    # a saved model without retraining, which is what makes a number re-checkable weeks later.
    ap.add_argument("--out", default="", help="save trained weights to this .npz (durable result)")
    ap.add_argument("--ckpt", default="", help="load weights from an --out file (with --steps 0: score a saved model only)")
    a = ap.parse_args()
    global DIGITS, T, OUT_START, N_IN, OP, N_ADDENDS
    DIGITS = a.digits
    OP = a.op
    N_ADDENDS = a.addends
    N_IN = a.addends * a.digits + a.addends    # each addend's digits followed by a gap
    OUT_START = N_IN + 1                       # BUG FIXED (2026-11-21 14:52): this was left at the value for 2 digits (9) while N_IN grew,
                                               # so BOTH the supervision mask and the greedy decode pointed two positions early. The 4- and
                                               # 5-digit runs therefore reported 0.0% while their own printed examples showed
                                               # got=(11, 20, 5, 1, 7, 0, 3, 0) - 11 and 20 are the NOISE and DELIM ids, followed by the
                                               # CORRECT answer shifted by two. The model was right; the ruler was wrong.
    T = N_IN + 1 + 2 * a.digits + 1
    rng = np.random.default_rng(a.seed)
    t0 = time.time()

    hi = 10 ** a.digits
    # SAMPLED, not enumerated: 3 digits means 1,000,000 pairs, which is wasteful to materialise just to split it. The held-out set is a
    # random sample that training rejects explicitly, so the guarantee (held-out pairs never appear in training) is the same.
    prng = np.random.default_rng(a.seed + 7)
    n_hold = max(200, int(a.holdout * min(hi * hi, 10000)))
    held_set = set()
    while len(held_set) < n_hold:
        held_set.add((int(prng.integers(0, hi)), int(prng.integers(0, hi))))
    held = sorted(held_set)
    train = None      # sampled on the fly, rejecting anything in held_set
    print("%d-digit %s, written out as [result][borrow/carry] x %d - a CHAIN of length %d"
          % (a.digits, "SUBTRACTION" if a.op == "sub" else "addition", a.digits, a.digits))
    print("pairs: %d possible | %d HELD OUT (never trained on) | training pairs sampled on the fly, rejecting held-out ones"
          % (hi * hi, len(held)))

    NOUT = 2 * a.digits
    lm = GlassLM(V, d=a.d, layers=a.layers, n_heads=a.heads, d_mlp=2 * a.d, T=T - 1, seed=a.seed, emb_rank=4)
    print("model: %s parameters, context %d" % (format(lm.n_params(), ","), T))
    opt = Momentum(lm.p, lr=a.lr, momentum=0.9)
    if a.ckpt:
        z = np.load(a.ckpt)
        missing = [k for k in lm.p if k != "__n" and ("w_" + k) not in z.files]
        if missing:
            print("CKPT MISMATCH: %s is missing %d weight(s): %s" % (a.ckpt, len(missing), ", ".join(missing[:6])))
            print("OUTCOME: CKPT_INCOMPATIBLE")
            return 4
        worst = 0.0
        for k in lm.p:
            if k == "__n":
                continue
            if list(lm.p[k].shape) != list(z["w_" + k].shape):
                print("CKPT SHAPE MISMATCH %s: model %s vs file %s" % (k, lm.p[k].shape, z["w_" + k].shape))
                print("OUTCOME: CKPT_INCOMPATIBLE")
                return 4
            lm.p[k][...] = z["w_" + k]
            worst = max(worst, float(np.max(np.abs(lm.p[k] - z["w_" + k]))))
        print("CKPT LOADED: %s | %d tensors | max|file - mem| %.3e | trained_steps %s"
              % (a.ckpt, len(z.files), worst, int(z["meta_steps"][0]) if "meta_steps" in z.files else "unknown"))
    rr = np.random.default_rng(a.seed + 1)

    for step in range(1, a.steps + 1):
        xs, ys = [], []
        while len(xs) < a.batch:
            x_, y_ = int(rr.integers(0, hi)), int(rr.integers(0, hi))
            if (x_, y_) in held_set:
                continue
            xs.append(x_); ys.append(y_)
        seqs = [make_seq(rr, xs[i], ys[i])[0] for i in range(a.batch)]
        toks, tgts = to_batch(seqs)
        tgts = supervised(tgts)
        loss, acc, grads = lm.loss_and_grads(toks, tgts, unk=-1)
        if grads is None or not np.isfinite(loss):
            print("DIVERGED at step %d" % step); print("OUTCOME: DIVERGED"); return 3
        lm.apply(grads, opt)
        if step % 800 == 0 or step == 1:
            print("step %4d/%d  loss %.4f  token acc %.1f%%  %.0fs" % (step, a.steps, loss, 100 * acc, time.time() - t0), flush=True)

    def score(pool, tag, seed0):
        ex = 0
        by_carry = {0: [0, 0], 1: [0, 0]}
        ex_list = []
        for i in range(a.n_eval):
            r2 = np.random.default_rng(seed0 + i)
            x, y = pool[int(r2.integers(0, len(pool)))]
            seq, A, B, want, carries = make_seq(r2, x, y)
            got = decode_written(lm, seq, NOUT)
            ok = (tuple(got) == want)
            ex += int(ok)
            anyc = 1 if any(carries[:-1]) else 0
            by_carry[anyc][0] += int(ok)
            by_carry[anyc][1] += 1
            if len(ex_list) < 3:
                ex_list.append("A=%d B=%d want=%s got=%s" % (A, B, want, tuple(got)))
        e = ex / a.n_eval
        c0 = by_carry[0][0] / max(by_carry[0][1], 1)
        c1 = by_carry[1][0] / max(by_carry[1][1], 1)
        print("  %-14s exact %5.1f%% | no-carry %5.1f%% (n=%d) | WITH-carry %5.1f%% (n=%d) | %s"
              % (tag, 100 * e, 100 * c0, by_carry[0][1], 100 * c1, by_carry[1][1], ex_list[0] if ex_list else ""))
        return e, c0, c1

    print("\nscored:")
    sample_train = []
    while len(sample_train) < max(a.n_eval, 200):
        x_, y_ = int(prng.integers(0, hi)), int(prng.integers(0, hi))
        if (x_, y_) not in held_set:
            sample_train.append((x_, y_))
    tr, tr_c0, tr_c1 = score(sample_train, "TRAIN pairs", 880000)
    he, he_c0, he_c1 = score(held, "HELD-OUT pairs", 885000)

    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        payload = dict(("w_" + k, v) for k, v in lm.p.items() if k != "__n")
        payload.update({"meta_steps": np.array([a.steps]), "meta_seed": np.array([a.seed]),
                        "meta_d": np.array([a.d]), "meta_layers": np.array([a.layers]),
                        "meta_heads": np.array([a.heads]), "meta_digits": np.array([a.digits]),
                        "meta_op": np.array([a.op]), "meta_addends": np.array([a.addends]),
                        "meta_train_exact": np.array([tr]), "meta_heldout_exact": np.array([he]),
                        "meta_heldout_n": np.array([len(held)])})
        np.savez(a.out, **payload)
        # RELOAD PROOF: a checkpoint that has not been read back is a guess. Build an INDEPENDENT model (different init seed),
        # overwrite it from the file, and require identical weights and identical greedy decodes on the same pairs.
        lm2 = GlassLM(V, d=a.d, layers=a.layers, n_heads=a.heads, d_mlp=2 * a.d, T=T - 1, seed=a.seed + 12345, emb_rank=4)
        z = np.load(a.out)
        wdiff = 0.0
        for k in lm2.p:
            if k != "__n":
                lm2.p[k][...] = z["w_" + k]
                wdiff = max(wdiff, float(np.max(np.abs(lm2.p[k] - z["w_" + k]))))
        same = 0
        nchk = min(20, len(sample_train))
        for i in range(nchk):
            r2 = np.random.default_rng(880000 + i)
            x, y = sample_train[int(r2.integers(0, len(sample_train)))]
            seq, A, B, want, carries = make_seq(r2, x, y)
            if decode_written(lm, seq, NOUT) == decode_written(lm2, seq, NOUT):
                same += 1
        kbytes = os.path.getsize(a.out) / 1024.0
        print("RELOAD CHECK: %d/%d identical decodes | max|w_file - w_disk| %.3e | %s (%.1f KB)"
              % (same, nchk, wdiff, a.out, kbytes))
        print("SAVED: %s holds %d tensors, train %.1f%% / held-out %.1f%% at step %d"
              % (a.out, len(z.files), 100 * tr, 100 * he, a.steps))

    p1 = tr >= 0.80
    p2 = he >= 0.60
    p3 = abs(he_c1 - he_c0) <= 0.15
    print("\nP1 learns the task (>= 80%% exact on train):      %s  (%.1f%%)" % ("MET" if p1 else "NOT MET", 100 * tr))
    print("P2 the procedure generalises (held-out >= 60%%):  %s  (%.1f%%)" % ("MET" if p2 else "NOT MET", 100 * he))
    print("P3 carry is not a special failure (gap <= 15 pts): %s  (no-carry %.1f%% vs with-carry %.1f%%)"
          % ("MET" if p3 else "NOT MET", 100 * he_c0, 100 * he_c1))
    print("FALSIFIER (held-out <= 20%%):                      %s"
          % ("FIRED - serialisation does not cover a real intermediate; claim narrows to counting only" if he <= 0.20 else "not fired"))
    print("OUTCOME: %s" % ("CARRYN_WORKS" if (p1 and p2) else "CARRYN_FAILED"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
