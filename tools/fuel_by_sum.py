#!/usr/bin/env python3
"""FUEL BY ANSWER MAGNITUDE: can a curriculum bootstrap, or is the support empty everywhere? (2026-11-14)

MEASURED SO FAR: on the generalising split (a+b >= 10) the model samples ZERO correct answers in 12,800 draws at 7,342
parameters, and still zero when the warm start is 8,000 steps (lens/runs/RL-FUEL-CAPACITY.txt) or when the model is widened
to 26,958 and 103,054 parameters (lens/runs/RL-FUEL-VS-CAPACITY.txt).

That leaves one question that decides whether our RL line can be rescued at all. Reward learning needs the good behaviour to
occur with SOME non-zero probability. If correct answers are absent everywhere, nothing can be reinforced. But if fuel exists
for the SMALLEST two-digit sums - 10 and 11, whose digits the model has already seen in prompts - then a curriculum by answer
magnitude can start inside the support and expand outward. That is the difference between "untestable task" and "wrong
schedule".

This measures fuel per target sum. Nothing is trained on gen data; the warm start is the shipped 400 steps on sums <= 9.

PREDICTIONS, WRITTEN BEFORE RUNNING:
  P1  fuel is NOT uniformly zero: at least one target sum in 10..18 has a non-zero correct-sample rate at G = 64;
  P2  the rate falls as the sum grows (10 > 12 > 15 > 18), because a two-digit answer needs a leading '1' and the model has
      never had to emit one after '=';
  P3  if any sum has fuel, a curriculum starting at the lowest fuel-positive sum is testable, and that is the next experiment.
FALSIFIER: every sum in 10..18 shows exactly zero fuel at G = 64 (12,800 draws per sum). Then the support is empty across the
whole generalising split at this capacity, verifier-only RL cannot be tested on this task by any schedule, and the RL line
must move to a task where correct behaviour is reachable - not be tuned further here.
Usage: python3 tools/fuel_by_sum.py [--group 64] [--prompts 60]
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
    ap.add_argument("--prompts", type=int, default=60)   # per target sum
    ap.add_argument("--warm", type=int, default=400)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--d", type=int, default=16)
    ap.add_argument("--hidden", type=int, default=64)
    a = ap.parse_args()

    rng = np.random.default_rng(a.seed)
    model = rl.TinyAdd(d=a.d, hidden=a.hidden, seed=a.seed)
    train = []
    while len(train) < 200:
        x, y = (int(v) for v in rng.integers(0, 10, size=2))
        if x + y <= 9:
            train.append((x, y))
    print("model %d params | warm start %d steps on %d pairs (sums <= 9)" % (model.count_parameters(), a.warm, len(train)))
    train_supervised(model, train, a.warm, a.lr, 16, a.seed)

    print("\n%-6s %-8s %-10s %-12s %s" % ("sum", "prompts", "answers", "correct", "rate"))
    any_fuel = False
    for total in range(10, 19):
        pairs = []
        while len(pairs) < a.prompts:
            x, y = (int(v) for v in rng.integers(0, 10, size=2))
            if x + y == total:
                pairs.append((x, y))
        correct = 0; drawn = 0
        for (x, y) in pairs:
            samples = rl.sample_answers(model, [(x, y)], group=a.group, temperature=1.0, rng=rng)
            correct += sum(1 for sm in samples if rl.reward_of(sm["pair"], sm["seq"]) == 1.0)
            drawn += len(samples)
        rate = 100.0 * correct / drawn
        if correct: any_fuel = True
        print("%-6d %-8d %-10d %-12d %.4f%%" % (total, len(pairs), drawn, correct, rate))

    print("\nP1 fuel exists for at least one sum -> %s" % ("HOLDS" if any_fuel else "FAILED"))
    if not any_fuel:
        print("FALSIFIER TRIGGERED: the support is empty across the whole generalising split at this capacity.")


if __name__ == "__main__":
    main()
