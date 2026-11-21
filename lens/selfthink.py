#!/usr/bin/env python3
"""selfthink.py - PHASE 6.1: the model thinking about its own answer, inside the network.

THE ASK (2026-11-21): "we have to build inside there its own thinking method while it is cleaning itself so it has some sort of common
sense ... when it has some common sense why it is training it can get much better and learn quickly."

A network cannot have common sense about its answers until it can tell a right answer from a wrong one WITHOUT the answer key. That is
the first mechanism, and everything else in phase 6 stands on it. So this file adds one thing and only one thing:

    a SELF-ASSESSMENT HEAD inside the network.

Beside every prediction the model outputs a score in [0,1] for "is this prediction of mine right?". It reads the SAME normalised
hidden state the answer is read from, and its gradient travels back through the SAME LayerNorm (that is what the `extra_dhn` hook in
glass_lm.py exists for, added today and proven not to disturb the certified backward pass: worst relative 4.633e-07).

WHY THE BASELINE MATTERS MORE THAN THE HEAD
Every model already has a crude self-assessment: the biggest softmax probability. If a dedicated head cannot beat that, it is a
decorative extra tensor and not a thinking mechanism. So every number here is reported TWICE - head against the trivial confidence
baseline - and the gate is a MARGIN, not an absolute.

PREDICTIONS, WRITTEN BEFORE THE RUN:
  P1 the head ranks its own correctness above chance: AUROC >= 0.70 on held-out answer tokens.
  P2 the head beats the trivial baseline: AUROC(head) - AUROC(max softmax) >= +0.02.
  P3 it is not a stuck constant: the scores actually spread (std >= 0.05 and at least 5% of positions below 0.5 and 5% above).
FALSIFIER: AUROC(head) < 0.60 -> the network's internal state does not carry enough information about its own correctness for an inner
  loop to act on, and PHASE 6 CLOSES rather than being patched into looking better.

HONEST LIMIT, STATED BEFORE THE NUMBER EXISTS: AUROC measures RANKING, not detection. A head can rank well and still be useless as a
threshold. That is why P3 exists and why the firing distribution is printed rather than summarised away.
"""
import argparse
import os
import sys
import time

import numpy as np

ROOT = os.environ.get("GLASSNET_ROOT", "/run/media/yahya/HARD DISK 4/GlassNet")
sys.path.insert(0, ROOT)

from lens.glass_lm import GlassLM, Momentum
from lens.memg import build, to_batch, rule_answer_start, PAD, V


def auroc(scores, labels):
    """Rank-based AUROC, written out so there is nothing hidden. labels: 0/1. Ties get the average rank."""
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    n1 = int(labels.sum())
    n0 = len(labels) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=np.float64)
    s_sorted = scores[order]
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        ranks[order[i:j + 1]] = avg
        i = j + 1
    return float((ranks[labels == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))


def evaluate(lm, head, seqs, T):
    """Returns per-answer-token (self_score, max_softmax, correct) using teacher forcing."""
    ss, ms, ok = [], [], []
    for s in seqs:
        toks, tgts = to_batch([s], T)
        logits, cache = lm.forward(toks)
        hn = cache[2].reshape(-1, lm.d)
        logits = logits.reshape(-1, lm.V)
        tg = tgts.reshape(-1)
        valid = np.ones(len(tg), dtype=bool)
        for t in range(len(s) - 1):
            if t + 1 < rule_answer_start(s):
                valid[t] = False
        if not valid.any():
            continue
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        pred = logits.argmax(axis=1)
        z = hn @ head["sw"] + head["sb"]
        for t in np.where(valid)[0]:
            ss.append(float(sigmoid(z[t])))
            ms.append(float(probs[t].max()))
            ok.append(int(pred[t] == tg[t]))
    return np.array(ss), np.array(ms), np.array(ok)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--T", type=int, default=10)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--alpha", type=float, default=0.5, help="weight of the self-assessment loss")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-rule-train", type=int, default=600)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    t0 = time.time()

    rule_tr, rule_te, facts = build(rng, n_rule_train=a.n_rule_train)
    mixed = rule_tr + facts
    lm = GlassLM(V, d=a.d, layers=a.layers, n_heads=a.heads, d_mlp=2 * a.d, T=a.T, seed=a.seed, emb_rank=4)
    head = {"sw": (np.random.default_rng(a.seed + 7).standard_normal(a.d) * 0.01).astype(np.float64), "sb": np.zeros(1)}
    lm.p["sw"] = head["sw"]
    lm.p["sb"] = head["sb"]
    print("model: %s parameters + self-assessment head %d params (%.3f%% of the model)"
          % (format(lm.n_params(), ","), a.d + 1, 100.0 * (a.d + 1) / (lm.n_params() + a.d + 1)))
    print("head reads the SAME hidden state the answer is read from, gradient through the SAME LayerNorm")

    opt = Momentum(lm.p, lr=a.lr, momentum=0.9)
    rr = np.random.default_rng(a.seed + 1)
    for step in range(1, a.steps + 1):
        idx = rr.integers(0, len(mixed), size=a.batch)
        toks, tgts = to_batch([mixed[i] for i in idx], a.T)

        logits, cache = lm.forward(toks)
        hn = cache[2].reshape(-1, lm.d)
        logits_flat = logits.reshape(-1, lm.V)
        tg = tgts.reshape(-1)
        valid = (tg != PAD)
        pred = logits_flat.argmax(axis=1)
        correct = (pred == tg).astype(np.float64)

        z = hn @ lm.p["sw"] + lm.p["sb"]
        s = sigmoid(z)
        # BCE with logits, on valid positions only, mean over them
        nv = max(int(valid.sum()), 1)
        eps = 1e-9
        head_loss = -np.mean(correct[valid] * np.log(s[valid] + eps) + (1 - correct[valid]) * np.log(1 - s[valid] + eps))
        ds = np.zeros_like(s)
        ds[valid] = (s[valid] - correct[valid]) / nv
        dsw = hn.T @ ds
        dsb = np.array([ds.sum()])
        dhn = ds[:, None] * lm.p["sw"][None, :]

        loss, acc, grads = lm.loss_and_grads(toks, tgts, unk=-1, extra_dhn=dhn.reshape(cache[2].shape))
        if grads is None or not np.isfinite(loss):
            print("ARM DIVERGED at step %d" % step); print("OUTCOME: DIVERGED"); return 3
        grads["sw"] = a.alpha * dsw
        grads["sb"] = a.alpha * dsb
        lm.apply(grads, opt)
        if step % 500 == 0 or step == 1:
            print("step %4d/%d  language loss %.4f  self-assessment loss %.4f  train acc %.2f%%  %.1fs"
                  % (step, a.steps, loss, head_loss, 100 * acc, time.time() - t0), flush=True)

    ss, ms, ok = evaluate(lm, lm.p, rule_te, a.T)
    a_head = auroc(ss, ok)
    a_base = auroc(ms, ok)
    print("\nheld-out answer tokens: %d, of which correct: %d (%.2f%%)" % (len(ok), int(ok.sum()), 100 * ok.mean()))
    print("%-40s %8.4f" % ("AUROC  self-assessment head", a_head))
    print("%-40s %8.4f" % ("AUROC  trivial baseline (max softmax)", a_base))
    print("%-40s %+8.4f" % ("margin (head - baseline)", a_head - a_base))
    print("\nself-score spread: mean %.3f  std %.3f  min %.3f  max %.3f  below 0.5 %.1f%%  above 0.5 %.1f%%"
          % (ss.mean(), ss.std(), ss.min(), ss.max(), 100 * (ss < 0.5).mean(), 100 * (ss > 0.5).mean()))

    p1 = a_head >= 0.70
    p2 = (a_head - a_base) >= 0.02
    p3 = (ss.std() >= 0.05) and (100 * (ss < 0.5).mean() >= 5) and (100 * (ss > 0.5).mean() >= 5)
    print("\nP1 head ranks its own correctness (AUROC >= 0.70):      %s  (%.4f)" % ("MET" if p1 else "NOT MET", a_head))
    print("P2 head beats the trivial softmax baseline (+0.02):     %s  (%+.4f)" % ("MET" if p2 else "NOT MET", a_head - a_base))
    print("P3 the score actually spreads (not a constant):         %s  (std %.3f)" % ("MET" if p3 else "NOT MET", ss.std()))
    print("FALSIFIER (AUROC < 0.60 -> phase 6 closes):             %s" % ("FIRED" if a_head < 0.60 else "not fired"))
    print("OUTCOME: %s" % ("SELF_THINKING_WORKS" if (p1 and p2 and a_head >= 0.60) else "SELF_THINKING_FAILED"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
