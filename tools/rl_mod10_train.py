#!/usr/bin/env python3
"""LENS-PG v2 on a task that HAS fuel: (a+b) mod 10. Does our RL learn at all when a reward is attainable?

WHY THIS TASK. docs/history/RL-EMPTY-SUPPORT.md: the exact-answer task has an EMPTY support - 0 correct samples in 34,560
draws - so 13 arms reinforced nothing. docs/history/RL-TEST-BED-WITH-FUEL.md: taking the answer mod 10 keeps the prompts and
the training data identical but makes the target ONE digit, and fuel appears: 15 correct digits in 12,800 draws across 12 of
200 generalising prompts (6.00%).

WHAT THIS DOES. Warm start 400 supervised steps on sums <= 9 (unchanged), measure greedy generalising accuracy, then run a
policy-gradient loop on the generalising prompts with the v2 machinery:
  * group-relative advantage with a variance gate - zero-variance groups are dropped AND counted (the reward is attainable
    but rare, so most groups will still be dead; that number is the point of reporting it);
  * advantage weights passed into rl.logp_selected, whose weights slot is exactly the policy-gradient multiplier;
  * greedy generalising accuracy measured again afterwards, so the comparison is against the model's OWN start.

PREDICTIONS, WRITTEN BEFORE THE RUN:
  P1  generalising greedy accuracy after RL is at least 2 points above the pre-RL baseline;
  P2  the dead-group fraction lands between 80% and 97% - fuel is 0.12% per sample, so a 16-sample group is correct rarely,
      and pretending otherwise would be the mistake v1 made;
  P3  in-domain accuracy (sums <= 9) does not fall by more than 3 points - the policy is not sacrificed to chase gen fuel.
FALSIFIER: if generalising accuracy does not beat the pre-RL baseline, then a reward this rare cannot drive learning at 7,342
parameters even with a non-empty support, and the conclusion moves from "wrong task" to "the method needs something that
AMPLIFIES rare successes" - rejection-sampling the 6% of prompts that ever pass, and training on those.
Usage: python3 tools/rl_mod10_train.py [--steps 600] [--group 16] [--seeds 0]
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

DIGIT_IDS = np.array([rl.VOCAB.index(d) for d in rl.DIGITS])


def rows_for(pairs, mod=10):
    X, Y = [], []
    for a, b in pairs:
        X.append(rl._pad(rl.encode_prompt(a, b)))
        Y.append(rl.VOCAB.index(str((a + b) % mod)))
    return np.asarray(X, dtype=np.int64), np.asarray(Y, dtype=np.int64)


def digit_logits(model, pairs):
    """Logits restricted to the ten digit tokens, one row per prompt."""
    X = np.asarray([rl._pad(rl.encode_prompt(a, b)) for (a, b) in pairs], dtype=np.int64)
    lg = np.asarray(model.logits_from_ids(X).data, dtype=np.float64)
    return lg[:, DIGIT_IDS]


def greedy_acc(model, pairs, mod=10):
    probs = digit_logits(model, pairs)
    pred = probs.argmax(axis=1)
    true = np.array([(a + b) % mod for (a, b) in pairs])
    return float((pred == true).mean())


def sample_group(model, pair, group, rng, temperature=1.0):
    lg = digit_logits(model, [pair] * group)[0] if group == 1 else digit_logits(model, [pair] * group)
    z = lg / temperature
    z = z - z.max(axis=1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(axis=1, keepdims=True)
    out = np.array([rng.choice(len(DIGIT_IDS), p=p[i]) for i in range(group)])
    return out


def run(seed, steps, group, lr, band, band_min, prompts_rl, eval_n, temperature=1.0, warm_lr=0.05):
    rng = np.random.default_rng(seed)
    model = rl.TinyAdd(seed=seed)

    train = []
    while len(train) < 200:
        x, y = (int(v) for v in rng.integers(0, 10, size=2))
        if x + y <= 9:
            train.append((x, y))
    Xtr, Ytr = rows_for(train)
    # SEPARATE OPTIMISERS (found 2026-11-14 by a sweep that accidentally changed both): the warm start always trains at
    # warm_lr, and only the RL phase uses lr. My first sweep varied ONE lr for both, so "in-domain before RL" read 38.50 /
    # 27.00 / 10.50 across arms that should have started identically - the warm start was being changed too.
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
    gen_rl = []
    while len(gen_rl) < prompts_rl:
        x, y = (int(v) for v in rng.integers(0, 10, size=2))
        if x + y >= 10:
            gen_rl.append((x, y))

    opt_rl = SGD(model.parameters(), lr=lr)
    acc_in_before = float((model.logits_from_ids(Xtr).data.argmax(axis=1) == Ytr).mean())
    acc_gen_before = greedy_acc(model, evals)

    dead = 0; groups = 0; rewards_seen = 0.0; correct_seen = 0
    for step in range(steps):
        pair = gen_rl[rng.integers(0, len(gen_rl))]
        target = (pair[0] + pair[1]) % 10
        toks = sample_group(model, pair, group, rng, temperature=temperature)
        rew = (toks == target).astype(np.float64)
        groups += 1
        rewards_seen += float(rew.mean()); correct_seen += int(rew.sum())
        sd = rew.std()
        if sd < 1e-8:
            dead += 1
            continue
        adv = (rew - rew.mean()) / (sd + 1e-9)
        adv = np.clip(adv, -3.0, 3.0)
        Xb = np.asarray([rl._pad(rl.encode_prompt(*pair)) for _ in range(group)], dtype=np.int64)
        logits = model.logits_from_ids(Xb)
        loss = rl.logp_selected(logits, toks, weights=-adv)
        opt_rl.zero_grad(); loss.backward(); opt_rl.step()

    acc_gen_after = greedy_acc(model, evals)
    acc_in_after = float((model.logits_from_ids(Xtr).data.argmax(axis=1) == Ytr).mean())
    return dict(seed=seed, steps=steps, group=group, acc_in_before=acc_in_before, acc_in_after=acc_in_after,
                acc_gen_before=acc_gen_before, acc_gen_after=acc_gen_after,
                dead_groups=dead, groups=groups, dead_fraction=dead / max(groups, 1),
                reward_mean=rewards_seen / max(groups, 1), correct_samples=correct_seen,
                samples=groups * group)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--group", type=int, default=16)
    ap.add_argument("--lr", type=float, default=0.05, help="RL-phase learning rate")
    ap.add_argument("--warm-lr", type=float, default=0.05, help="warm-start learning rate, held FIXED across arms")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--prompts-rl", type=int, default=200)
    ap.add_argument("--eval-n", type=int, default=400)
    ap.add_argument("--temperature", type=float, default=1.0,
                    help="sampling temperature during RL. Measured fuel on (a+b) mod 10: T=1 0.117%%, T=2 1.59%%, "
                         "T=4 4.67%%, T=8 7.14%% of samples correct, with the share of prompts that CAN succeed rising "
                         "6%% -> 55%% -> 93.5%% -> 99%%. Exploration is the fuel knob, not the estimator.")
    a = ap.parse_args()
    out = []
    for s in a.seeds:
        r = run(s, a.steps, a.group, a.lr, (0.0005, 0.5), 8, a.prompts_rl, a.eval_n, temperature=a.temperature, warm_lr=a.warm_lr)
        print("seed %d | gen greedy %.2f%% -> %.2f%% (%+.2f) | in-domain %.2f%% -> %.2f%% (%+.2f) | dead %.1f%% | reward mean %.4f | correct samples %d of %d"
              % (r["seed"], 100*r["acc_gen_before"], 100*r["acc_gen_after"], 100*(r["acc_gen_after"]-r["acc_gen_before"]),
                 100*r["acc_in_before"], 100*r["acc_in_after"], 100*(r["acc_in_after"]-r["acc_in_before"]),
                 100*r["dead_fraction"], r["reward_mean"], r["correct_samples"], r["samples"]))
        out.append(r)
    if len(out) > 1:
        d = [100*(x["acc_gen_after"]-x["acc_gen_before"]) for x in out]
        print("\nmean gen change %+.2f points over %d seeds (values: %s)" % (np.mean(d), len(d), ", ".join("%+.2f" % v for v in d)))
        print("P1 gen +2 points -> %s" % ("HOLDS" if np.mean(d) >= 2 else "FAILED"))
        print("P2 dead between 80-97%% -> %s" % ("HOLDS" if 0.80 <= np.mean([x["dead_fraction"] for x in out]) <= 0.97 else "FAILED"))
        di = [100*(x["acc_in_after"]-x["acc_in_before"]) for x in out]
        print("P3 in-domain loss <= 3 points -> %s (%+.2f)" % ("HOLDS" if np.mean(di) >= -3 else "FAILED", np.mean(di)))


if __name__ == "__main__":
    main()
