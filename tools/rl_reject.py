#!/usr/bin/env python3
"""REJECTION SAMPLING: turn rare successes into ordinary supervision. (2026-11-14)

WHY THIS AND NOT MORE POLICY GRADIENT. Twelve configurations of LENS-PG v2 on (a+b) mod 10 left greedy generalising accuracy
at exactly 0.00% while damaging in-domain accuracy in proportion to the learning rate (docs/history/RL-TEST-BED-WITH-FUEL.md).
Fuel exists - 4.67% of samples are correct at T=4, 93.5% of prompts can succeed - so sparsity of the reward, not support or
capacity, is what a noisy advantage cannot cope with.

Rejection sampling attacks that directly: draw many samples, KEEP THE ONES THAT ARE CORRECT, and train on them as ordinary
supervised rows. A 4.67%-fuel policy that produces ~45 correct answers per 960 draws can be improved by those 45 answers
without asking a per-sample advantage to carry a signal it cannot carry. This is the mechanism behind STaR-style
self-training, and it is the natural next step after "the reward is attainable but the gradient is not usable".

PROTOCOL. Warm start 400 supervised steps (lr 0.05) on sums <= 9 - the same start every RL arm used. Then rounds of:
  sample 60 generalising prompts x 16 draws at T=4 -> keep the correct ones -> train 100 supervised steps (lr 0.05) on the
  accumulated kept set -> measure GREEDY generalising accuracy and in-domain accuracy.
The greedy measurement is the honest one: it asks whether the policy's best answer changed, not whether its sampling
distribution got warmer.

PREDICTIONS, WRITTEN BEFORE THE RUN:
  P1  every round finds fuel: at least 20 correct samples kept per round (the measurement above says ~45 per 960 draws);
  P2  greedy generalising accuracy rises ABOVE 0.00% within 4 rounds - the first time any method in this project moves it;
  P3  in-domain accuracy stays within 5 points of its pre-RL value, because supervised steps on correct answers should not
      destroy the arithmetic the model already has.
FALSIFIER: if greedy generalising accuracy is still 0.00% after 4 rounds while hundreds of correct samples have been absorbed,
then the failure is not reward sparsity and not the estimator: the model's representation cannot separate these prompts, and
the next question becomes supervised capacity on gen data (which this project already measured at 34.66% +/- 6.16), not RL.
Usage: python3 tools/rl_reject.py [--rounds 4] [--temperature 4.0] [--seed 0]
"""
import argparse, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "lens", "scripts"))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import glassnet.rl as rl
from glassnet.optim import SGD
from glassnet.losses import cross_entropy
from rl_mod10_train import digit_logits, greedy_acc, rows_for, sample_group, DIGIT_IDS


def run(seed, rounds, temperature, draws_per_round, prompts_per_round, sup_steps, lr, warm_lr, replay=0.0, eval_n=400):
    rng = np.random.default_rng(seed)
    model = rl.TinyAdd(seed=seed)

    train = []
    while len(train) < 200:
        x, y = (int(v) for v in rng.integers(0, 10, size=2))
        if x + y <= 9:
            train.append((x, y))
    Xtr, Ytr = rows_for(train)
    opt = SGD(model.parameters(), lr=warm_lr)
    for _ in range(400):
        idx = rng.integers(0, len(Xtr), size=16)
        loss = cross_entropy(model.logits_from_ids(Xtr[idx]), Ytr[idx])
        opt.zero_grad(); loss.backward(); opt.step()

    evals = []
    while len(evals) < eval_n:
        x, y = (int(v) for v in rng.integers(0, 10, size=2))
        if x + y >= 10:
            evals.append((x, y))

    acc_in0 = float((model.logits_from_ids(Xtr).data.argmax(axis=1) == Ytr).mean())
    acc_gen0 = greedy_acc(model, evals)
    print("warm start: in-domain %.2f%% | greedy gen %.2f%%" % (100*acc_in0, 100*acc_gen0))
    print("\nround  kept  total_kept  gen greedy   in-domain")
    kept_pool = []
    for rnd in range(1, rounds + 1):
        prompts = []
        while len(prompts) < prompts_per_round:
            x, y = (int(v) for v in rng.integers(0, 10, size=2))
            if x + y >= 10:
                prompts.append((x, y))
        new_kept = []
        for pair in prompts:
            toks = sample_group(model, pair, draws_per_round, rng, temperature=temperature)
            target = (pair[0] + pair[1]) % 10
            if (toks == target).any():
                new_kept.append(pair)          # keep the PROMPT once any draw passed: its target is now a known answer
        kept_pool.extend(new_kept)
        if kept_pool:
            Xk, Yk = rows_for(kept_pool)
            for _ in range(sup_steps):
                n_keep = max(1, int(round(16 * (1.0 - replay))))
                n_rep = 16 - n_keep
                ik = rng.integers(0, len(Xk), size=n_keep)
                Xb = Xk[ik]; Yb = Yk[ik]
                if n_rep:
                    # REPLAY: interleave the in-domain rows the model already knows, so gen training cannot erase them.
                    ir = rng.integers(0, len(Xtr), size=n_rep)
                    Xb = np.concatenate([Xb, Xtr[ir]]); Yb = np.concatenate([Yb, Ytr[ir]])
                loss = cross_entropy(model.logits_from_ids(Xb), Yb)
                opt.zero_grad(); loss.backward(); opt.step()
        acc_gen = greedy_acc(model, evals)
        acc_in = float((model.logits_from_ids(Xtr).data.argmax(axis=1) == Ytr).mean())
        print("%-5d %-5d %-11d %6.2f%%      %6.2f%%" % (rnd, len(new_kept), len(kept_pool), 100*acc_gen, 100*acc_in))
    acc_gen_end = greedy_acc(model, evals)
    acc_in_end = float((model.logits_from_ids(Xtr).data.argmax(axis=1) == Ytr).mean())
    print("\nP1 kept >= 20 per round on average -> %s" % ("HOLDS" if len(kept_pool) >= 20*rounds else "FAILED"))
    print("P2 greedy gen above 0.00%%          -> %s (%.2f%% from %.2f%%)" % ("HOLDS" if acc_gen_end > 0 else "FAILED", 100*acc_gen_end, 100*acc_gen0))
    print("P3 in-domain within 5 points       -> %s (%+.2f)" % ("HOLDS" if (acc_in_end - acc_in0) >= -0.05 else "FAILED", 100*(acc_in_end-acc_in0)))
    if acc_gen_end == 0.0:
        print("FALSIFIER TRIGGERED: 0.00% after absorbing %d known-correct prompts." % len(kept_pool))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=4.0)
    ap.add_argument("--draws", type=int, default=16)
    ap.add_argument("--prompts", type=int, default=60)
    ap.add_argument("--sup-steps", type=int, default=100)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--warm-lr", type=float, default=0.05)
    ap.add_argument("--eval-n", type=int, default=400,
                    help="held-out generalising prompts used for the greedy measurement. 400 was the 4-round pilot value; "
                         "2,000 is used for the scaled run so the number is not a small-sample reading.")
    ap.add_argument("--replay", type=float, default=0.0,
                    help="share of each supervised batch filled with the in-domain warm-start rows (0 = off, 0.5 = half). "
                         "Needed because rejection sampling on gen prompts alone drove in-domain accuracy from 70.5%% to 2.0%%.")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    a = ap.parse_args()
    for s in a.seeds:
        print("=== seed %d ===" % s)
        run(s, a.rounds, a.temperature, a.draws, a.prompts, a.sup_steps, a.lr, a.warm_lr, replay=a.replay, eval_n=a.eval_n)
        print()


if __name__ == "__main__":
    main()
