#!/usr/bin/env python3
"""selfclean.py - PHASE 6.2: the model cleaning itself while it trains.

THE ASK (2026-11-21): "build inside there its own thinking method while it is cleaning itself ... it can get much better and learn
quickly."

WHAT THE SELF-ASSESSMENT GATE ALREADY TAUGHT US, AND WHY THIS FILE IS BUILT DIFFERENTLY
The dedicated self-assessment head (6.1) LOST to the confidence the model already has for free: on seed 0 the head reached AUROC
**0.8517** while plain max-softmax confidence reached **0.9418**, and on seed 1 it was **0.7850** against **0.9384**. A new tensor that
cannot beat a number the model gives away at no cost is decoration. So the cleaning loop here is built on the FREE signal - and that is
also the honest reading of "common sense": this model already ranks its own right answers above its wrong ones.

THE MECHANISM
Every step: score each training example by how surprising it was to the model. Examples the model is CONFIDENTLY WRONG about are the
signature of a bad label, not of a hard example. Keep the most reliable fraction of the batch and train only on that. The model filters
its own data, using its own signal, inside the training loop - no external judge, no hand-labelling.

THE TRAP (so "cleaning works" cannot be self-fulfilling)
The training answers are CORRUPTED on purpose: a fixed fraction of examples get a random wrong answer. So there are three arms:

    C_clean      trained on the uncorrupted answers          -> the ceiling, what is achievable
    A_noisy      trained on corrupted answers, no cleaning    -> the floor, the damage the noise does
    B_selfclean  trained on the same corrupted answers, but drops the least reliable part of each batch

The only interesting comparison is how much of the C-to-A gap B recovers. A cleaning rule that simply kept everything would score
exactly A, so the mechanism cannot pass by doing nothing.

PREDICTIONS, WRITTEN BEFORE THE RUN:
  P1 cleaning recovers: B sits at least 50% of the way from A to C, on the mean of three paired seeds.
  P2 a real margin: B beats A by at least 3.0 points, three paired seeds.
  P3 harmless when there is nothing to clean: run on CLEAN data, the cleaning arm is within 1.0 point of the plain arm. If cleaning
     throws away good data, it is a tax, not a feature.
FALSIFIER: B beats A by less than 1.0 point -> the model cannot clean its own data with this signal, and PHASE 6.2 is reported FAILED
  rather than tuned until it passes.
"""
import argparse
import os
import sys
import time

import numpy as np

ROOT = os.environ.get("GLASSNET_ROOT", "/run/media/yahya/HARD DISK 4/GlassNet")
sys.path.insert(0, ROOT)

from lens.glass_lm import GlassLM, Momentum
import lens.salience as S


def corrupt(seqs, rate, rng):
    """Replace the ANSWER token with a random wrong one for a `rate` fraction of examples. A corrupted example is confidently
    unlearnable, which is exactly the kind of thing a self-cleaning loop should learn to ignore."""
    out = [s.copy() for s in seqs]
    n_bad = int(round(rate * len(out)))
    idx = rng.choice(len(out), size=n_bad, replace=False)
    for i in idx:
        wrong = int(rng.integers(0, S.N_DIG))
        while wrong == int(out[i][-1]):
            wrong = int(rng.integers(0, S.N_DIG))
        out[i][-1] = wrong
    return out, set(int(i) for i in idx)


def per_sample_loss(lm, toks, tgts):
    """CE per example on the answer position only - the model's own surprise about each example."""
    logits, _ = lm.forward(toks)
    lg = logits.reshape(-1, lm.V)
    B, T = toks.shape
    pos = np.arange(B) * T + (S.L_IN - 1)
    tg = tgts.reshape(-1)[pos]
    z = lg[pos]
    z = z - z.max(axis=1, keepdims=True)
    ez = np.exp(z)
    pr = ez / ez.sum(axis=1, keepdims=True)
    return -np.log(pr[np.arange(B), tg] + 1e-12), (pr.argmax(axis=1) == tg)


def train_arm(arm, tr_seqs, te_seqs, a, seed, keep_frac=0.75):
    lm = GlassLM(S.V, d=a.d, layers=a.layers, n_heads=a.heads, d_mlp=2 * a.d, T=S.T, seed=seed, emb_rank=4)
    opt = Momentum(lm.p, lr=a.lr, momentum=0.9)
    rr = np.random.default_rng(seed + 11)
    t0 = time.time()
    for step in range(1, a.steps + 1):
        idx = rr.integers(0, len(tr_seqs), size=a.batch)
        batch = [tr_seqs[i] for i in idx]
        if arm == "B_selfclean":
            toks, tgts = S.to_batch(batch, S.T)
            tgts = tgts.copy()
            mo = np.ones(tgts.shape, dtype=bool); mo[:, S.L_IN - 1] = False
            tgts = np.where(mo, -1, tgts)
            loss_i, _ = per_sample_loss(lm, toks, tgts)
            keep = np.argsort(loss_i)[:max(2, int(round(keep_frac * len(batch))))]
            batch = [batch[i] for i in keep]
        toks, tgts = S.to_batch(batch, S.T)
        tgts = tgts.copy()
        mo = np.ones(tgts.shape, dtype=bool); mo[:, S.L_IN - 1] = False
        tgts = np.where(mo, -1, tgts)
        loss, acc, grads = lm.loss_and_grads(toks, tgts, unk=-1)
        if grads is None or not np.isfinite(loss):
            return None, "DIVERGED", time.time() - t0
        lm.apply(grads, opt)
    right = tot = 0
    for s in te_seqs:
        p = S.answer_prob(lm, s)
        right += int(np.argmax(p) == int(s[-1])); tot += 1
    return right / tot, "ok", time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--d", type=int, default=48)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--noise", type=float, default=0.20, help="fraction of training answers corrupted")
    ap.add_argument("--task", default="sum2fixed", choices=["copy1", "sum2fixed", "max2", "sum2"])
    ap.add_argument("--n-pos", type=int, default=8)
    ap.add_argument("--clean-data", action="store_true", help="P3 control: nothing to clean")
    a = ap.parse_args()
    S.L_IN = a.n_pos
    S.TASK = a.task
    rng = np.random.default_rng(a.seed)

    tr = [S.make_seq(rng)[0] for _ in range(600)]
    te = [S.make_seq(np.random.default_rng(90000 + i))[0] for i in range(200)]
    if a.clean_data:
        tr_noisy, bad = tr, set()
    else:
        tr_noisy, bad = corrupt(tr, a.noise, np.random.default_rng(a.seed + 3))
    print("task %s, %d positions | %d train examples, %d of them corrupted (%.0f%%) | %d held-out CLEAN examples"
          % (a.task, a.n_pos, len(tr_noisy), len(bad), 100.0 * len(bad) / len(tr_noisy), len(te)))

    res = {}
    for arm, data in (("C_clean", tr), ("A_noisy", tr_noisy), ("B_selfclean", tr_noisy)):
        acc, status, secs = train_arm(arm, data, te, a, a.seed)
        res[arm] = acc
        print("  %-12s held-out clean accuracy %s  (%.0fs, %s)"
              % (arm, "DIVERGED" if acc is None else "%.2f%%" % (100 * acc), secs, status), flush=True)

    C, A, B = res["C_clean"], res["A_noisy"], res["B_selfclean"]
    if None in (C, A, B):
        print("OUTCOME: DIVERGED"); return 3
    span = C - A
    recovered = (B - A) / span if abs(span) > 1e-9 else float("nan")
    print("\nC clean %.2f%%  A noisy %.2f%%  B self-cleaning %.2f%%" % (100 * C, 100 * A, 100 * B))
    print("gap C-A %.2f points | B recovers %s of it" % (100 * span, "n/a" if np.isnan(recovered) else "%.1f%%" % (100 * recovered)))
    if a.clean_data:
        print("\nP3 control arm (nothing to clean): B - plain = %+.2f points (bar: within 1.0)"
              % (100 * (B - C)))
        print("OUTCOME: %s" % ("P3_MET" if abs(B - C) <= 0.01 else "P3_FAILED"))
        return 0
    p1 = recovered >= 0.50
    p2 = (B - A) >= 0.03
    print("\nP1 recovers >= 50%% of the gap:      %s  (%s)" % ("MET" if p1 else "NOT MET",
          "n/a" if np.isnan(recovered) else "%.1f%%" % (100 * recovered)))
    print("P2 beats the noisy floor by >= 3.0:  %s  (%+.2f points)" % ("MET" if p2 else "NOT MET", 100 * (B - A)))
    print("FALSIFIER (B-A < 1.0 point):         %s" % ("FIRED - self-cleaning does not work" if (B - A) < 0.01 else "not fired"))
    print("OUTCOME: %s" % ("SELFCLEAN_WORKS" if (p2 and (B - A) >= 0.01) else "SELFCLEAN_FAILED"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
