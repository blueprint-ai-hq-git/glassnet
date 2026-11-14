#!/usr/bin/env python3
"""FUEL CHECK: does ANY correct sample exist on the generalising split? (2026-11-14)

WHY THIS EXISTS. Three LENS-PG v2 attempts plus nine earlier arms all measured acc_gen = 0.00 on the a+b >= 10 split - 13
consecutive zeros. The conclusion from that is that the OBJECTIVE is the blocker, not the advantage estimator. But there is
one question underneath that is cheaper and more decisive than any reward redesign:

    if the model NEVER samples a correct answer, then NO self-training method can start - not policy gradient, not
    rejection-sampling fine-tuning, not STaR - because there is nothing correct to reinforce. A zero gradient is a
    consequence of a reward that is always wrong, and no estimator can manufacture fuel that is not there.

So this does not train anything. It measures whether the fuel exists: sample G answers per prompt from a warm-started
policy on the gen split and count how many are actually correct.

PROTOCOL (mirrors the harness so its numbers are comparable):
  * warm start: 400 supervised steps at lr 0.05, batch 16 on sums <= 9 ONLY - the same warm start the RL arms used, which
    is why acc_gen = 0.00 after it: the model has never been shown an answer of 10 or more;
  * then 200 gen prompts (a+b >= 10), G = 64 samples each at temperature 1.0 = 12,800 drawn answers;
  * a sample counts as correct when rl.reward_of() returns 1.0 (exact integer match, repetition punished).

PREDICTIONS, WRITTEN BEFORE RUNNING:
  P1  at least 1% of PROMPTS produce at least one correct sample at G = 64. If true, our own method has fuel and the next
      step is rejection-sampling self-training (keep the correct samples, supervised-train on them, repeat);
  P2  the mean per-prompt success rate on gen is above 0.1% but far below the curriculum band (0.10-0.90), which would mean
      the band must be widened DOWNWARDS for this task rather than the objective redesigned.
FALSIFIER: zero correct samples in 12,800 draws means the generalising task is unreachable by sampling at this model size.
Then no self-training method can start, the honest result is that this line must stop rather than be tuned, and the 13 zeros
are explained by a reachable-when-taught / unreachable-when-sampled gap rather than by our estimator.
Usage: python3 tools/fuel_check.py [--group 64] [--prompts 200] [--warm 400]
"""
import argparse, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "lens", "scripts"))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import glassnet.rl as rl
from rl_compare import train_supervised


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", type=int, default=64)
    ap.add_argument("--prompts", type=int, default=200)
    ap.add_argument("--warm", type=int, default=400)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    # CAPACITY knobs: TinyAdd(d, hidden) is already parameterised, so capacity can be swept without touching the model.
    # Defaults are the shipped model (d=16, hidden=64 -> 7,342 parameters).
    ap.add_argument("--d", type=int, default=16)
    ap.add_argument("--hidden", type=int, default=64)
    a = ap.parse_args()

    rng = np.random.default_rng(a.seed)
    model = rl.TinyAdd(d=a.d, hidden=a.hidden, seed=a.seed)
    print("model: d=%d hidden=%d -> %d parameters" % (a.d, a.hidden, model.count_parameters()))

    train = []
    while len(train) < 200:
        x, y = (int(v) for v in rng.integers(0, 10, size=2))
        if x + y <= 9:
            train.append((x, y))
    print("warm start: %d supervised steps on %d pairs (sums <= 9 only, same as the RL arms)" % (a.warm, len(train)))
    train_supervised(model, train, a.warm, a.lr, 16, a.seed)

    gen = []
    while len(gen) < a.prompts:
        x, y = (int(v) for v in rng.integers(0, 10, size=2))
        if x + y >= 10:
            gen.append((x, y))
    print("sampling: %d gen prompts (a+b >= 10) x G=%d = %d answers" % (len(gen), a.group, len(gen) * a.group))

    per_prompt = []
    total = correct = 0
    for (x, y) in gen:
        samples = rl.sample_answers(model, [(x, y)], group=a.group, temperature=1.0, rng=rng)
        hits = sum(1 for sm in samples if rl.reward_of(sm["pair"], sm["seq"]) == 1.0)
        per_prompt.append(hits / float(len(samples)))
        correct += hits
        total += len(samples)

    rates = np.array(per_prompt)
    with_any = int((rates > 0).sum())
    in_band = int((((rates >= 0.10) & (rates <= 0.90))).sum())
    print("\n--- FUEL ---")
    print("answers drawn            %d" % total)
    print("correct answers          %d  (%.4f%%)" % (correct, 100.0 * correct / total))
    print("prompts with >=1 correct %d of %d  (%.2f%%)" % (with_any, len(rates), 100.0 * with_any / len(rates)))
    print("prompts inside 0.10-0.90 %d  (the curriculum band as shipped)" % in_band)
    print("mean per-prompt rate     %.4f%%   max %.2f%%" % (100.0 * rates.mean(), 100.0 * rates.max()))
    print("\nP1 >= 1%% of prompts produce a correct sample -> %s (%.2f%%)"
          % ("HOLDS" if 100.0 * with_any / len(rates) >= 1.0 else "FAILED", 100.0 * with_any / len(rates)))
    print("P2 mean rate above 0.1%% but below the band   -> %s (%.4f%% mean, %d in band)"
          % ("HOLDS" if (100.0 * rates.mean() > 0.1 and in_band == 0) else "FAILED", 100.0 * rates.mean(), in_band))
    if correct == 0:
        print("\nFALSIFIER TRIGGERED: zero correct samples in %d draws. No self-training method can start here." % total)


if __name__ == "__main__":
    main()
