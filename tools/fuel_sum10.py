#!/usr/bin/env python3
"""A TEST BED WITH FUEL: same arithmetic, but the answer always fits in the model's action space. (2026-11-14)

WHY. docs/history/RL-EMPTY-SUPPORT.md measured that verifier-only RL on "a + b" is untestable: the two-digit answers never
appear in 34,560 sampled draws, at any capacity or warm-start length, so there was nothing to reinforce. That is not a fault
in the estimator - it is a task where the correct action sits OUTSIDE the model's sampled support.

THE FIX, and it is deliberately minimal: keep the prompts and keep the training data identical, but make the target
(a + b) mod 10 - always ONE digit. Training data is unchanged (every sum <= 9 is its own mod-10 answer, so the same 200
warm-start pairs apply). What changes is that a generalising prompt (a+b >= 10) now has an answer made of a token the model
has already seen thousands of times, so it can be produced by luck. That is exactly the property verifier-only RL requires.

This tool only MEASURES FUEL. It trains nothing with RL. If fuel exists here, the next experiment is a real RL arm on this
task; if it does not, the problem is deeper than task choice and the emitted-digit distribution below will say so.

PROTOCOL: 400 supervised steps (lr 0.05, batch 16) on 200 pairs with a+b <= 9, exactly the shipped warm start, then 200
generalising prompts (a+b >= 10) x G = 64 sampled digits.

PREDICTIONS, WRITTEN BEFORE RUNNING:
  P1  fuel exists: at least 1% of gen prompts produce a correct sample at G = 64. The correct action is a single digit and
      all ten digits are in the model's output space, so some draws should land on it;
  P2  the fuel rate is far below the 0.10-0.90 curriculum band, closer to chance (~10%) than to success, which would mean
      the band must be widened downwards on this task.
FALSIFIER: zero correct digits in 12,800 draws means the post-"=' distribution has collapsed onto one token, which the
emitted-digit histogram will show directly - and then the model needs entropy or a different head before any RL arm is
meaningful.
Usage: python3 tools/fuel_sum10.py [--group 64] [--prompts 200]
"""
import argparse, os, sys
from collections import Counter
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "lens", "scripts"))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import glassnet.rl as rl
from glassnet.optim import SGD
from glassnet.losses import cross_entropy

DIGIT_IDS = [rl.VOCAB.index(d) for d in rl.DIGITS]


def rows_for(pairs, mod=10):
    """One supervised row per prompt: context is the full prompt, target is a SINGLE digit."""
    X, Y = [], []
    for a, b in pairs:
        X.append(rl._pad(rl.encode_prompt(a, b)))
        Y.append(rl.VOCAB.index(str((a + b) % mod)))
    return np.asarray(X, dtype=np.int64), np.asarray(Y, dtype=np.int64)


def sample_digit(model, a, b, rng, temperature=1.0):
    ids = np.asarray([rl._pad(rl.encode_prompt(a, b))], dtype=np.int64)
    lg = np.asarray(model.logits_from_ids(ids).data[0], dtype=np.float64)[DIGIT_IDS]
    z = lg / temperature
    z = z - z.max()
    p = np.exp(z)
    p /= p.sum()
    return int(rng.choice(len(DIGIT_IDS), p=p))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", type=int, default=64)
    ap.add_argument("--prompts", type=int, default=200)
    ap.add_argument("--warm", type=int, default=400)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--temperature", type=float, default=1.0,
                    help="sampling temperature. Higher = flatter distribution = more exploration = MORE FUEL. "
                         "At 10 digit choices, a flat distribution gives 10%% fuel, which is what RL needs.")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    model = rl.TinyAdd(seed=a.seed)
    train = []
    while len(train) < 200:
        x, y = (int(v) for v in rng.integers(0, 10, size=2))
        if x + y <= 9:
            train.append((x, y))
    X, Y = rows_for(train)
    opt = SGD(model.parameters(), lr=a.lr)
    for step in range(a.warm):
        idx = rng.integers(0, len(X), size=a.batch)
        loss = cross_entropy(model.logits_from_ids(X[idx]), Y[idx])
        opt.zero_grad(); loss.backward(); opt.step()
    acc_tr = float((model.logits_from_ids(X).data.argmax(axis=1) == Y).mean())
    print("model %d params | warm start %d steps | in-domain (sums<=9) accuracy %.2f%%"
          % (model.count_parameters(), a.warm, 100.0 * acc_tr))

    gen = []
    while len(gen) < a.prompts:
        x, y = (int(v) for v in rng.integers(0, 10, size=2))
        if x + y >= 10:
            gen.append((x, y))

    correct = 0; drawn = 0; per_prompt = []
    hist = Counter()
    for (x, y) in gen:
        target = (x + y) % 10
        hits = 0
        for _ in range(a.group):
            d = sample_digit(model, x, y, rng, temperature=a.temperature)
            hist[d] += 1
            if d == target:
                hits += 1
            drawn += 1
        correct += hits
        per_prompt.append(hits / float(a.group))

    rates = np.asarray(per_prompt)
    with_any = int((rates > 0).sum())
    print("\n--- FUEL on (a+b) mod 10 ---")
    print("digits drawn             %d" % drawn)
    print("correct digits           %d  (%.4f%%)" % (correct, 100.0 * correct / drawn))
    print("prompts with >=1 correct %d of %d  (%.2f%%)" % (with_any, len(rates), 100.0 * with_any / len(rates)))
    print("mean per-prompt rate     %.4f%%   max %.2f%%" % (100.0 * rates.mean(), 100.0 * rates.max()))
    top = ", ".join("%d:%.1f%%" % (d, 100.0 * c / drawn) for d, c in hist.most_common(5))
    print("emitted digits (top 5)   %s" % top)
    print("\nP1 fuel exists (>=1%% of prompts) -> %s (%.2f%%)"
          % ("HOLDS" if 100.0 * with_any / len(rates) >= 1.0 else "FAILED", 100.0 * with_any / len(rates)))
    print("P2 rate below the 0.10-0.90 band  -> %s (mean %.2f%%)"
          % ("HOLDS" if rates.mean() < 0.10 else "FAILED", 100.0 * rates.mean()))
    if correct == 0:
        print("\nFALSIFIER TRIGGERED: zero correct digits in %d draws - the post-'=' distribution has collapsed." % drawn)


if __name__ == "__main__":
    main()
