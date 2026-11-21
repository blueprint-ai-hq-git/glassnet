#!/usr/bin/env python3
"""carry.py - L8 at the next level: two-digit addition WITH A CARRY, written out one token at a time.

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
N_IN = 8                    # a1 a0 b1 b0 + 4 decoys
T = N_IN + 1 + 4            # input + DELIM + units + carry + tens + STOP
OUT_START = N_IN + 1        # first written token


def expected(a, b):
    a1, a0 = divmod(a, 10)
    b1, b0 = divmod(b, 10)
    s0 = a0 + b0
    return s0 % 10, (1 if s0 >= 10 else 0), (a1 + b1 + (1 if s0 >= 10 else 0)) % 10


def make_seq(rng, a=None, b=None):
    if a is None:
        a, b = int(rng.integers(0, 100)), int(rng.integers(0, 100))
    toks = rng.integers(NOISE0, NOISE0 + N_NOISE, size=N_IN)
    toks[0], toks[1] = a // 10, a % 10
    toks[4], toks[5] = b // 10, b % 10            # note: b sits at positions 4,5 - a real gap to cross
    u, c, t = expected(a, b)
    return np.concatenate([toks, [DELIM], [u, c, t, STOP]]).astype(np.int64), a, b, (u, c, t)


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


def decode_triple(lm, seq):
    ctx = list(seq[:OUT_START])
    got = []
    for _ in range(3):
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
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    t0 = time.time()

    pairs = [(i, j) for i in range(100) for j in range(100)]
    order = np.random.default_rng(a.seed + 7).permutation(len(pairs))
    n_hold = int(len(pairs) * a.holdout)
    held = [pairs[i] for i in order[:n_hold]]
    train = [pairs[i] for i in order[n_hold:]]
    print("two-digit addition with carry, written out as [units][carry][tens]")
    print("pairs: %d total | %d train | %d HELD OUT (never trained on)" % (len(pairs), len(train), len(held)))

    lm = GlassLM(V, d=a.d, layers=a.layers, n_heads=a.heads, d_mlp=2 * a.d, T=T - 1, seed=a.seed, emb_rank=4)
    print("model: %s parameters, context %d" % (format(lm.n_params(), ","), T))
    opt = Momentum(lm.p, lr=a.lr, momentum=0.9)
    rr = np.random.default_rng(a.seed + 1)

    for step in range(1, a.steps + 1):
        pick = rr.integers(0, len(train), size=a.batch)
        seqs = [make_seq(rr, *train[i])[0] for i in pick]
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
            seq, A, B, want = make_seq(r2, x, y)
            got = decode_triple(lm, seq)
            ok = (tuple(got) == want)
            ex += int(ok)
            by_carry[want[1]][0] += int(ok)
            by_carry[want[1]][1] += 1
            if len(ex_list) < 4:
                ex_list.append(("A=%d B=%d want=%s got=%s" % (A, B, want, tuple(got))))
        e = ex / a.n_eval
        c0 = by_carry[0][0] / max(by_carry[0][1], 1)
        c1 = by_carry[1][0] / max(by_carry[1][1], 1)
        print("  %-14s exact %5.1f%% | no-carry %5.1f%% (n=%d) | WITH-carry %5.1f%% (n=%d) | %s"
              % (tag, 100 * e, 100 * c0, by_carry[0][1], 100 * c1, by_carry[1][1], ex_list[0] if ex_list else ""))
        return e, c0, c1

    print("\nscored:")
    tr, tr_c0, tr_c1 = score(train, "TRAIN pairs", 880000)
    he, he_c0, he_c1 = score(held, "HELD-OUT pairs", 885000)

    p1 = tr >= 0.80
    p2 = he >= 0.60
    p3 = abs(he_c1 - he_c0) <= 0.15
    print("\nP1 learns the task (>= 80%% exact on train):      %s  (%.1f%%)" % ("MET" if p1 else "NOT MET", 100 * tr))
    print("P2 the procedure generalises (held-out >= 60%%):  %s  (%.1f%%)" % ("MET" if p2 else "NOT MET", 100 * he))
    print("P3 carry is not a special failure (gap <= 15 pts): %s  (no-carry %.1f%% vs with-carry %.1f%%)"
          % ("MET" if p3 else "NOT MET", 100 * he_c0, 100 * he_c1))
    print("FALSIFIER (held-out <= 20%%):                      %s"
          % ("FIRED - serialisation does not cover a real intermediate; claim narrows to counting only" if he <= 0.20 else "not fired"))
    print("OUTCOME: %s" % ("CARRY_WORKS" if (p1 and p2) else "CARRY_FAILED"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
