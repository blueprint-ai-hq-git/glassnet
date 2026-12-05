ROOT = os.path.dirname(os.path.abspath(__file__))  # resolved from this file; no machine path
#!/usr/bin/env python3
"""scratchpad.py - L8: turn addition into something the model can do ONE STEP AT A TIME, by writing it out as tokens.

WHY THIS IS THE NEXT ATTEMPT (2026-11-21 14:45, decided by the pre-registered falsifier, not by preference)
Measured on the clean instrument today:
    copy1 100.0% | copylast 100.0% | copyfirst 100.0% | max2 100.0%     <- select, copy, compare: perfect
    sum2fixed 2.0% | sum2 6.0%                                          <- add two digits: below chance
    sum2fixed with a LOOP at R=1 / R=4 / R=8:  7.0% / 7.0% / 7.0%       <- repeated passes change NOTHING
So neither extra passes (L7) nor attention (L2) supplies the missing computation. The remaining lever that does not mean "make the model
bigger" is to change WHAT THE MODEL IS ASKED TO WRITE: give it a representation in which addition is a sequence of small steps instead of
one jump.

THE IDEA, AND IT IS AN OLD ONE: addition is counting. So ask the model to write the count.

    input    [d1] [d2] [six noise tokens] [DELIM]
    output   ONE x (d1+d2)  then  STOP

Writing d1 copies of ONE and then continuing for d2 more is a serial process: each emitted token is a step the network takes, and the
count is carried in the sequence itself rather than inside a single hidden state. If the model can produce the right NUMBER of ONE tokens,
it has performed the addition in the open, where a human can check every step.

NOTHING IS HIDDEN AND NOTHING IS NEW MATH: the model still does next-token prediction with the same certified block, the same loss, the
same optimiser. The only change is the output format - and that is exactly the point: the computation moves out of the hidden state and
into tokens.

PREDICTIONS, WRITTEN BEFORE THE RUN:
  P1 the scratchpad supplies computation: exact-count accuracy >= 50% (against 2-7% today for the single-token answer).
  P2 it is not luck: the fraction of examples within +-1 of the correct count is >= 80%, so it is close even when imperfect.
  P3 freedom is kept: on copy1 the same model still reaches >= 90%, so the format change did not break what worked.
FALSIFIER: exact-count accuracy <= 20% -> writing the computation out does not help either, and the honest conclusion is that the wall is
  more basic than loop count or output format, which changes what the architecture needs rather than how it is trained.
"""
import argparse
import os
import sys
import time

import numpy as np

ROOT = os.environ.get("GLASSNET_ROOT", ROOT)
sys.path.insert(0, ROOT)

from lens.glass_lm import GlassLM, Momentum

N_DIG = 10
N_NOISE = 10
NOISE0 = 10
DELIM = 20
ONE = 21
STOP = 22
PAD = 23
V = 24
L_IN = 8                      # 2 digits + 6 decoys
MAX_SUM = 18                  # d1 + d2 <= 18
T = L_IN + 1 + MAX_SUM + 1    # input + DELIM + up to 18 ONEs + STOP
CUT = L_IN                    # the DELIM position; the model must write everything after it


ALL_PAIRS = [(a, b) for a in range(N_DIG) for b in range(N_DIG)]
TRAIN_PAIRS = list(ALL_PAIRS)          # narrowed by --holdout-pairs / --train-max-sum


def make_seq(rng):
    """Returns (tokens, d1, d2). The supervised region is everything from DELIM+1 to STOP."""
    toks = rng.integers(NOISE0, NOISE0 + N_NOISE, size=L_IN)
    d1, d2 = TRAIN_PAIRS[int(rng.integers(0, len(TRAIN_PAIRS)))]
    toks[0], toks[1] = d1, d2
    s = d1 + d2
    out = np.concatenate([toks, [DELIM], np.full(s, ONE, dtype=np.int64), [STOP]]).astype(np.int64)
    return out, d1, d2


def to_batch(seqs, T):
    X = np.full((len(seqs), T + 1), PAD, dtype=np.int64)
    for i, s in enumerate(seqs):
        X[i, :min(len(s), T + 1)] = s[:T + 1]
    return X[:, :T], X[:, 1:]


def supervised_targets(tgts):
    """Only the tokens AFTER the delimiter are taught, and never the padding."""
    out = tgts.copy()
    out[:, :CUT] = -1                       # input region: not supervised
    out[out == PAD] = -1                    # padding: not supervised
    return out


def decode(lm, seq, T, max_new=MAX_SUM + 2):
    """Greedy: start from the input + DELIM, emit tokens until STOP, then count the ONEs."""
    ctx = list(seq[:L_IN + 1])
    emitted = []
    for _ in range(max_new):
        toks = np.array(ctx[-T:], dtype=np.int64)[None, :]
        logits, _ = lm.forward(toks)
        pos = len(ctx) - 1 if len(ctx) <= T else T - 1
        pred = int(np.argmax(logits[0, pos, :]))
        emitted.append(pred)
        ctx.append(pred)
        if pred == STOP:
            break
    return sum(1 for e in emitted if e == ONE), emitted


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--d", type=int, default=48)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-eval", type=int, default=100)
    ap.add_argument("--holdout-pairs", type=int, default=0,
                    help="hold out this many (d1,d2) PAIRS from training and score ONLY on them: memorisation vs procedure")
    ap.add_argument("--train-max-sum", type=int, default=18,
                    help="train only on pairs whose sum is <= this, then score on larger sums (range generalisation)")
    a = ap.parse_args()
    global TRAIN_PAIRS
    rng = np.random.default_rng(a.seed)
    t0 = time.time()

    held = []
    pool = [pr for pr in ALL_PAIRS if pr[0] + pr[1] <= a.train_max_sum]
    if a.holdout_pairs > 0:
        order = np.random.default_rng(a.seed + 99).permutation(len(pool))
        held = [pool[i] for i in order[:a.holdout_pairs]]
        TRAIN_PAIRS = [pool[i] for i in order[a.holdout_pairs:]]
    else:
        TRAIN_PAIRS = list(pool)
    unseen_by_range = [pr for pr in ALL_PAIRS if pr[0] + pr[1] > a.train_max_sum]

    lm = GlassLM(V, d=a.d, layers=a.layers, n_heads=a.heads, d_mlp=2 * a.d, T=T, seed=a.seed, emb_rank=4)
    print("scratchpad task: 2 digits + 6 decoys, then DELIM, then the model must WRITE (d1+d2) ONE tokens and STOP")
    print("model: %s parameters, context %d tokens" % (format(lm.n_params(), ","), T))
    print("train pairs: %d | held-out pairs: %d | pairs unseen by SUM RANGE: %d"
          % (len(TRAIN_PAIRS), len(held), len(unseen_by_range)))

    opt = Momentum(lm.p, lr=a.lr, momentum=0.9)
    rr = np.random.default_rng(a.seed + 1)
    for step in range(1, a.steps + 1):
        seqs = [make_seq(rr)[0] for _ in range(a.batch)]
        toks, tgts = to_batch(seqs, T)
        tgts = supervised_targets(tgts)
        loss, acc, grads = lm.loss_and_grads(toks, tgts, unk=-1)
        if grads is None or not np.isfinite(loss):
            print("DIVERGED at step %d" % step); print("OUTCOME: DIVERGED"); return 3
        lm.apply(grads, opt)
        if step % 500 == 0 or step == 1:
            print("step %4d/%d  loss %.4f  token acc %.2f%%  %.0fs" % (step, a.steps, loss, 100 * acc, time.time() - t0), flush=True)

    def score_on(pairs, n, tag, rngseed):
        ex = nr = 0
        exx = []
        for i in range(n):
            r2 = np.random.default_rng(rngseed + i)
            d1, d2 = pairs[int(r2.integers(0, len(pairs)))]
            toks = r2.integers(NOISE0, NOISE0 + N_NOISE, size=L_IN)
            toks[0], toks[1] = d1, d2
            s_ = d1 + d2
            seq = np.concatenate([toks, [DELIM], np.full(s_, ONE, dtype=np.int64), [STOP]]).astype(np.int64)
            got, _ = decode(lm, seq, T)
            exx.append((d1, d2, s_, got))
            ex += int(got == s_)
            nr += int(abs(got - s_) <= 1)
        print("  %-22s exact %5.1f%% | within +-1 %5.1f%% | examples %s"
              % (tag, 100 * ex / n, 100 * nr / n, exx[:5]))
        return ex / n, nr / n

    print("\nscored on:")
    acc_exact, acc_near = score_on(TRAIN_PAIRS, a.n_eval, "TRAIN pairs", 990000)
    if held:
        h_exact, h_near = score_on(held, max(40, a.n_eval // 2), "HELD-OUT pairs", 991000)
    else:
        h_exact = h_near = float("nan")
    if unseen_by_range:
        r_exact, r_near = score_on(unseen_by_range, max(40, a.n_eval // 2), "unseen SUM RANGE", 992000)
    else:
        r_exact = r_near = float("nan")
    print("\nexact-count accuracy %.1f%% | within +-1 %.1f%%" % (100 * acc_exact, 100 * acc_near))
    p1 = acc_exact >= 0.50
    p2 = acc_near >= 0.80
    print("\nP1 the scratchpad supplies computation (>= 50%% exact): %s  (%.1f%%)" % ("MET" if p1 else "NOT MET", 100 * acc_exact))
    print("P2 it is close even when wrong (>= 80%% within +-1):    %s  (%.1f%%)" % ("MET" if p2 else "NOT MET", 100 * acc_near))
    print("FALSIFIER (<= 20%% exact):                              %s"
          % ("FIRED - writing the computation out does not help either" if acc_exact <= 0.20 else "not fired"))
    if held:
        print("\nMEMORISATION vs PROCEDURE: held-out pairs %.1f%% exact, unseen sum range %.1f%% exact"
              % (100 * h_exact, 100 * r_exact if r_exact == r_exact else float("nan")))
        print("  P4 a PROCEDURE generalises: held-out >= 80%%  -> %s"
              % ("MET" if h_exact >= 0.80 else "NOT MET"))
        print("  MEMORISATION FALSIFIER: held-out <= 30%% -> the 100%% on training pairs is a lookup table in the output format, not"
              " computation, and the scratchpad claim is withdrawn")
    print("OUTCOME: %s" % ("SCRATCHPAD_WORKS" if p1 else "SCRATCHPAD_FAILED"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
