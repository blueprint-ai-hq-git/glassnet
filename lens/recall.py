#!/usr/bin/env python3
"""recall.py - HOW FAR BACK CAN THIS MODEL READ? The measurement that decides whether L1 memory is needed at all.

THE QUESTION THIS ANSWERS
The readable memory bank (L1) paid +0.49 against a +1.0 bar on ordinary text and is marked HANGING. But ordinary next-token text never
asks the model to reach far back - the answer is almost always a few tokens away - so that test could not have shown anything. Before
building memory in a new shape, this file measures the thing memory exists for: **retrieval at a distance**. If the model reads 20
positions back perfectly with plain attention, an explicit bank is redundant and L1 closes honestly. If it collapses at 4, memory has a
measured job to do and we know exactly which distances it must fix.

THE TASK (synthetic, generated here)
  24 random digits, then ONE query token, then the answer.
  Query token `10 + q` means "output the digit that is q positions back from the end".
  So a single trained model is scored per distance q = 0..19, and every distance is measured on the same weights - no confound from
  different models or different training runs.

PREDICTIONS, WRITTEN BEFORE THE RUN:
  P1 near distance works: accuracy at q = 0,1,2 averages >= 80%.
  P2 far distance fails: accuracy at q = 16..19 averages <= 25%.
  P3 the curve declines with distance: Spearman(q, accuracy) <= -0.70.
FALSIFIER: if every distance averages >= 80%, plain attention already reads 20 positions back at this size, the explicit memory bank is
  REDUNDANT, and L1 closes as "not needed at this scale" - which is a real answer, not a failure.

HONEST LIMIT: this measures retrieval by POSITION (the query token says how far back). It does not test retrieval by CONTENT ("find the
only 7"). Those are different capabilities and a negative result here would not license a claim about the other.
"""
import argparse
import os
import sys
import time

import numpy as np

ROOT = os.environ.get("GLASSNET_ROOT", "/run/media/yahya/HARD DISK 4/GlassNet")
sys.path.insert(0, ROOT)

from lens.glass_lm import GlassLM, Momentum

N_DIGITS = 24
Q_MAX = 19                          # distances measured: 0..19
Q_BASE = 10                         # query token id = Q_BASE + q
PAD = Q_BASE + Q_MAX + 1            # 30
V = PAD + 1                         # 31
T = N_DIGITS + 2                    # 24 digits + query + answer
PREDICT_AT = T - 2                  # position whose target is the answer


def make_seq(rng, q=None):
    q = int(rng.integers(0, Q_MAX + 1)) if q is None else q
    digits = rng.integers(0, 10, size=N_DIGITS)
    ans = int(digits[N_DIGITS - 1 - q])
    seq = np.concatenate([digits, [Q_BASE + q, ans]]).astype(np.int64)
    return seq, q, ans


def to_batch(seqs):
    X = np.full((len(seqs), T), PAD, dtype=np.int64)
    for i, s in enumerate(seqs):
        X[i, :len(s)] = s
    return X[:, :T - 1], X[:, 1:]


def answer_logits(lm, seq):
    """The distribution over the answer token, from the position just before it."""
    toks = np.concatenate([seq[:-1]]).astype(np.int64)[None, :]
    logits, _ = lm.forward(toks)
    return logits[0, PREDICT_AT, :10]          # answers are digits 0-9


def spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(np.float64)
    rb = np.argsort(np.argsort(b)).astype(np.float64)
    ra -= ra.mean(); rb -= rb.mean()
    den = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / den) if den > 0 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--d", type=int, default=48)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--per-q", type=int, default=40, help="held-out examples per distance")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    t0 = time.time()

    lm = GlassLM(V, d=a.d, layers=a.layers, n_heads=a.heads, d_mlp=2 * a.d, T=T - 1, seed=a.seed, emb_rank=4)
    print("task: %d digits, one query token says how far back, answer = that digit | distances 0..%d | vocabulary %d"
          % (N_DIGITS, Q_MAX, V))
    print("model: %s parameters, context %d tokens" % (format(lm.n_params(), ","), T))

    opt = Momentum(lm.p, lr=a.lr, momentum=0.9)
    rr = np.random.default_rng(a.seed + 1)
    for step in range(1, a.steps + 1):
        seqs = [make_seq(rr)[0] for _ in range(a.batch)]
        toks, tgts = to_batch(seqs)
        tgts = tgts.copy()
        mask_other = np.ones(tgts.shape, dtype=bool)
        mask_other[:, PREDICT_AT] = False
        tgts = np.where(mask_other, -1, tgts)      # supervise ONLY the answer position
        loss, acc, grads = lm.loss_and_grads(toks, tgts, unk=-1)
        if grads is None or not np.isfinite(loss):
            print("DIVERGED at step %d" % step); print("OUTCOME: DIVERGED"); return 3
        lm.apply(grads, opt)
        if step % 500 == 0 or step == 1:
            print("step %4d/%d  loss %.4f  %.1fs" % (step, a.steps, loss, time.time() - t0), flush=True)

    # ---- accuracy per distance, same weights ----
    acc = {}
    for q in range(Q_MAX + 1):
        right = 0
        for i in range(a.per_q):
            seq, qq, ans = make_seq(np.random.default_rng(770000 + q * 1000 + i), q=q)
            lg = answer_logits(lm, seq)
            right += int(np.argmax(lg) == ans)
        acc[q] = right / a.per_q
    print("\nlast supervised language loss: %.4f" % loss)
    print("%-10s %s" % ("distance", "answer accuracy"))
    for q in range(Q_MAX + 1):
        bar = "#" * max(1, int(round(acc[q] * 30)))
        print("  %-8d %6.1f%%  %s" % (q, 100 * acc[q], bar))
    near = np.mean([acc[0], acc[1], acc[2]])
    far = np.mean([acc[q] for q in range(16, 20)])
    rho = spearman(np.arange(Q_MAX + 1), np.array([acc[q] for q in range(Q_MAX + 1)]))
    print("\nnear (q=0..2) mean %.1f%% | far (q=16..19) mean %.1f%% | Spearman(q, accuracy) %.3f"
          % (100 * near, 100 * far, rho))
    p1 = near >= 0.80
    p2 = far <= 0.25
    p3 = rho <= -0.70
    print("\nP1 near distance works (>= 80%%):          %s  (%.1f%%)" % ("MET" if p1 else "NOT MET", 100 * near))
    print("P2 far distance fails (<= 25%%):            %s  (%.1f%%)" % ("MET" if p2 else "NOT MET", 100 * far))
    print("P3 curve declines (Spearman <= -0.70):     %s  (%.3f)" % ("MET" if p3 else "NOT MET", rho))
    if all(acc[q] >= 0.80 for q in range(Q_MAX + 1)):
        print("\nFALSIFIER FIRED: every distance is above 80%%, so plain attention already reads %d positions back at this size and the"
              % N_DIGITS)
        print("explicit memory bank is REDUNDANT here. L1 closes as 'not needed at this scale' - a real answer, not a failure.")
        print("OUTCOME: MEMORY_REDUNDANT")
        return 0
    print("Falsifier (all distances >= 80%%): not fired")
    print("OUTCOME: %s" % ("RETRIEVAL_DEGRADES_WITH_DISTANCE" if (p1 and p2) else "CURVE_INCONCLUSIVE"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
