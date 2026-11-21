#!/usr/bin/env python3
"""focus.py - "make it learn 10x faster", turned into a measurable question instead of an adjective.

THE ASK, IN THE OWNER'S WORDS (2026-11-21): "10 times better in training - it understands the data really quickly", and separately "it
knows what is important and what is not". This file tests the one lever that exists for both at once: spend the learning on the tokens the
model is NOT already sure about, and see whether it reaches the same accuracy in fewer steps.

WHY THIS LEVER AND NOT SOMETHING INVENTED: today's self-assessment measurement showed the model ALREADY ranks its own correct answers
above its wrong ones at **0.93 AUROC** from plain max-softmax confidence, for zero extra parameters, and a dedicated head could not beat it.
So the "what is important" signal already exists - it is the model's own uncertainty. The open question is whether USING it in the loss
buys speed. That is exactly what a 10x claim needs to show.

THE TASK: two-digit addition with a carry, written out as [units][carry][tens] - the task measured at 100.0% today, which means the arms
are compared on something that provably can be learned, and the difference between them is only the step count.

TWO ARMS, same data, same seed, same everything else:
    A_uniform   every supervised token counts the same
    B_focus     each supervised token is weighted by (1 - p_max)^gamma, its own uncertainty, renormalised to mean 1

MEASUREMENT: **steps to reach 90% token accuracy** (the definition the 10x goal needs), plus final exact accuracy on held-out pairs so speed
cannot be bought by giving up correctness.

PREDICTIONS, WRITTEN BEFORE THE RUN:
  P1 focusing cuts the steps needed: B reaches 90% token accuracy in at least 20% fewer steps than A, on the mean of two seeds.
  P2 it is not bought with accuracy: final exact held-out accuracy in B is within 1.0 point of A.
FALSIFIER: if B needs the same or more steps than A, uncertainty-focusing does not speed learning on this task, and the honest statement is
  that the 10x goal gets NO support from this lever - so the speed has to come from somewhere else, and the next place to look is the data
  itself (curriculum, ordering), not the loss.
"""
import argparse
import os
import sys
import time

import numpy as np

ROOT = os.environ.get("GLASSNET_ROOT", "/run/media/yahya/HARD DISK 4/GlassNet")
sys.path.insert(0, ROOT)

from lens.glass_lm import GlassLM, Momentum
import lens.carry as C


def quick_token_acc(lm, train, rng, n=64):
    """Token accuracy on a small fresh batch, used to find the step where 90% is first reached."""
    seqs = [C.make_seq(rng, *train[int(rng.integers(0, len(train)))])[0] for _ in range(n)]
    toks, tgts = C.to_batch(seqs)
    tg = C.supervised(tgts)
    mask = tg.reshape(-1) != -1
    logits, _ = lm.forward(toks)
    pred = logits.reshape(-1, lm.V).argmax(axis=1)
    return float((pred[mask] == tg.reshape(-1)[mask]).mean())


def train_arm(arm, seed, train, held, a):
    lm = GlassLM(C.V, d=a.d, layers=a.layers, n_heads=a.heads, d_mlp=2 * a.d, T=C.T - 1, seed=seed, emb_rank=4)
    opt = Momentum(lm.p, lr=a.lr, momentum=0.9)
    rr = np.random.default_rng(seed + 1)
    erng = np.random.default_rng(seed + 77)
    steps_to_90 = None
    t0 = time.time()
    for step in range(1, a.steps + 1):
        pick = rr.integers(0, len(train), size=a.batch)
        seqs = [C.make_seq(rr, *train[int(i)])[0] for i in pick]
        toks, tgts = C.to_batch(seqs)
        tgts = C.supervised(tgts)

        w = None
        if arm == "B_focus":
            logits, _ = lm.forward(toks)                    # one extra forward: the uncertainty is the model's OWN
            lg = logits.reshape(-1, lm.V)
            z = lg - lg.max(axis=1, keepdims=True)
            ez = np.exp(z)
            p = ez / ez.sum(axis=1, keepdims=True)
            pmax = p.max(axis=1)
            w = np.power(1.0 - pmax, a.gamma)
            m = tgts.reshape(-1) != -1
            if m.any() and w[m].mean() > 0:
                w = w / w[m].mean()                          # renormalise so the two arms have the same total loss scale
            w = w.reshape(tgts.shape)

        loss, acc, grads = lm.loss_and_grads(toks, tgts, unk=-1, pos_weight=w)
        if grads is None or not np.isfinite(loss):
            return None, None, "DIVERGED", time.time() - t0
        lm.apply(grads, opt)

        if steps_to_90 is None and step % 50 == 0:
            if quick_token_acc(lm, train, erng) >= 0.90:
                steps_to_90 = step
        if step % 400 == 0 or step == 1:
            print("  %-9s step %4d/%d  loss %.4f  token acc %.1f%%  %s  %.0fs"
                  % (arm, step, a.steps, loss, 100 * acc,
                     ("steps-to-90=%d" % steps_to_90) if steps_to_90 else "", time.time() - t0), flush=True)

    exact = 0
    for i in range(a.n_eval):
        r2 = np.random.default_rng(770000 + i)
        x, y = held[int(r2.integers(0, len(held)))]
        seq, A_, B_, want = C.make_seq(r2, x, y)
        got = C.decode_triple(lm, seq)
        exact += int(tuple(got) == want)
    return steps_to_90 if steps_to_90 else a.steps, exact / a.n_eval, "ok", time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--d", type=int, default=48)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-eval", type=int, default=200)
    a = ap.parse_args()

    pairs = [(i, j) for i in range(100) for j in range(100)]
    order = np.random.default_rng(a.seed + 7).permutation(len(pairs))
    held = [pairs[i] for i in order[:2000]]
    train = [pairs[i] for i in order[2000:]]
    print("task: 2-digit addition with carry, [units][carry][tens] - a task measured at 100.0%% today")
    print("pairs: %d train | %d held out | gamma %.2f | %d steps max" % (len(train), len(held), a.gamma, a.steps))
    print("A_uniform = every token counts the same;  B_focus = weight (1 - p_max)^gamma, the model's own uncertainty")

    res = {}
    for arm in ("A_uniform", "B_focus"):
        s90, acc, status, secs = train_arm(arm, a.seed, train, held, a)
        res[arm] = (s90, acc)
        print("  RESULT %-9s steps-to-90%% = %s | final exact held-out = %s | %.0fs"
              % (arm, s90, "DIVERGED" if acc is None else "%.2f%%" % (100 * acc), secs), flush=True)

    A, B = res["A_uniform"], res["B_focus"]
    if A[1] is None or B[1] is None:
        print("OUTCOME: DIVERGED"); return 3
    cut = (A[0] - B[0]) / float(A[0])
    print("\nsteps to 90%% token accuracy:  uniform %d | focus %d | cut %.1f%%" % (A[0], B[0], 100 * cut))
    print("final exact held-out:          uniform %.2f%% | focus %.2f%% | difference %+.2f points"
          % (100 * A[1], 100 * B[1], 100 * (B[1] - A[1])))
    p1 = cut >= 0.20
    p2 = abs(B[1] - A[1]) <= 0.01
    print("\nP1 focusing cuts steps by >= 20%%:        %s  (%.1f%%)" % ("MET" if p1 else "NOT MET", 100 * cut))
    print("P2 no accuracy is given up (<= 1 point):   %s  (%+.2f points)" % ("MET" if p2 else "NOT MET", 100 * (B[1] - A[1])))
    print("FALSIFIER (focus needs the same or more): %s" % ("FIRED - uncertainty focusing does not speed learning here" if cut <= 0 else "not fired"))
    print("OUTCOME: %s" % ("FOCUS_SPEEDS_LEARNING" if (p1 and p2) else "FOCUS_DOES_NOT_HELP"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
