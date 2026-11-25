"""HOW LITTLE MEMORY DO WE NEED? Replay works; now find the smallest buffer that still works.

The forgetting run (lens/runs/FORGETTING.out) showed the mechanism plainly: plain backprop lost 93.5 points of task A while
learning task B, and replay lost only 2.5 while still learning B to 95.8%. But that arm replayed ALL 4,000 task-A examples -
it kept the entire past, which is exactly the thing we cannot afford at scale.

THE QUESTION: does replay need the whole past, or does a small buffer do the same job? If a few hundred examples hold the
line, then continuous learning costs constant memory instead of growing memory - which is the brain's trick (the hippocampus
does not store every day, it replays samples).

ARMS (same model, same seeds, same step budget, same held-out pairs):
  none      no replay, the control
  buf128    replay from 128 kept examples
  buf512    replay from 512
  buf4096   replay from all 4,000 (the arm that already worked)
Seeds 7 and 8, so a single lucky initialisation cannot carry the conclusion.

PREDICTIONS, WRITTEN BEFORE RUNNING:
  P1  no-replay forgets at least 40 points at BOTH seeds           (the effect is real, not one seed)
  P2  buf512 retains at least 80% of task A                        (constant memory would be enough)
  P3  retention is monotone in buffer size: 128 <= 512 <= 4096
  P4  buf4096 keeps task-B accuracy within 3 points of no-replay
FALSIFIER: if buf512 retains less than 50%, replay needs the whole past and "constant memory" is FALSE for this design -
that would be the important finding, not a failure to hide.
"""
import json
import os
import time

import numpy as np

from exp_forgetting import (BATCH, D, H, LR, SEED, STEPS_A, STEPS_B, V, Net, split_pairs, train)

ARMS = [("none", None), ("buf128", 128), ("buf512", 512), ("buf4096", 4096)]
SEEDS = [7, 8]


def run_one(name, buf, seed, A_tr, A_he, B_tr, B_he):
    rng = np.random.default_rng(seed)
    net = Net(seed=seed)
    train(net, A_tr, STEPS_A, rng)
    a_before = net.accuracy(A_he)
    replay = None if buf is None else A_tr[:buf]
    train(net, B_tr, STEPS_B, rng, replay=replay)
    a_after = net.accuracy(A_he)
    b_acc = net.accuracy(B_he)
    print("  %-8s seed %d  A %.1f%% -> %.1f%%  FORGET %+5.1f pts   B %.1f%%"
          % (name, seed, 100 * a_before, 100 * a_after, 100 * (a_before - a_after), 100 * b_acc), flush=True)
    return {"arm": name, "buffer": buf, "seed": seed, "accA_before": a_before,
            "accA_after": a_after, "forget_points": a_before - a_after, "accB": b_acc}


def main():
    print("=== HOW SMALL CAN THE REPLAY MEMORY BE? %s ===" % time.strftime("%Y-%m-%d %H:%M:%S"))
    print("steps %d+%d, batch %d, seeds %s" % (STEPS_A, STEPS_B, BATCH, SEEDS))
    print()
    rng = np.random.default_rng(1234)
    A_tr, A_he = split_pairs("+", 4000, 400, rng)
    B_tr, B_he = split_pairs("-", 4000, 400, rng)
    res = []
    for seed in SEEDS:
        for name, buf in ARMS:
            res.append(run_one(name, buf, seed, A_tr, A_he, B_tr, B_he))
        print()

    print("=== VERDICT (per arm, both seeds) ===")
    summary = {}
    for name, buf in ARMS:
        rows = [r for r in res if r["arm"] == name]
        ret = [r["accA_after"] / max(r["accA_before"], 1e-9) for r in rows]
        fg = [r["forget_points"] for r in rows]
        bb = [r["accB"] for r in rows]
        summary[name] = {"retention_mean": float(np.mean(ret)), "retention_min": float(np.min(ret)),
                         "forget_mean": float(np.mean(fg)), "accB_mean": float(np.mean(bb))}
        print("  %-8s retention mean %5.1f%% (worst seed %5.1f%%)  forget %+5.1f pts  B %5.1f%%"
              % (name, 100 * np.mean(ret), 100 * np.min(ret), 100 * np.mean(fg), 100 * np.mean(bb)))
    print()
    none_ = summary["none"]
    p1 = all(r["forget_points"] >= 0.40 for r in res if r["arm"] == "none")
    p2 = summary["buf512"]["retention_min"] >= 0.80
    p3 = summary["buf128"]["retention_mean"] <= summary["buf512"]["retention_mean"] <= summary["buf4096"]["retention_mean"]
    p4 = (none_["accB_mean"] - summary["buf4096"]["accB_mean"]) <= 0.03
    print("  P1 both seeds forget >=40 pts      : %s" % ("MET" if p1 else "NOT MET"))
    print("  P2 buf512 retains >=80%% worst seed : %s  (%.1f%%)" % ("MET" if p2 else "NOT MET",
                                                                  100 * summary["buf512"]["retention_min"]))
    print("  P3 retention monotone in buffer    : %s" % ("MET" if p3 else "NOT MET"))
    print("  P4 buf4096 keeps B within 3 pts    : %s  (gap %+.1f)"
          % ("MET" if p4 else "NOT MET", 100 * (summary["buf4096"]["accB_mean"] - none_["accB_mean"])))
    print()
    r512 = 100 * summary["buf512"]["retention_min"]
    r0 = 100 * none_["retention_min"]
    if summary["buf512"]["retention_min"] < 0.50:
        print("  FALSIFIER FIRED: a 512-example buffer retains only %.1f%%. Replay needs the whole past, so continuous "
              "learning costs growing memory - constant memory is FALSE for this design." % r512)
    elif not p2:
        print("  RETENTION_BELOW_BAR: 512 examples keep %.1f%% against %.1f%% with no replay, which is a large gain but MISSES "
              "the pre-registered 80%% bar. The honest label is 'bounded memory helps, 512 is not enough', NOT 'solved'." % (r512, r0))
    else:
        print("  CONSTANT MEMORY HOLDS: 512 replayed examples keep %.1f%% of the old skill against %.1f%% with no replay, "
              "meeting the bar." % (r512, r0))
    os.makedirs("lens/runs", exist_ok=True)
    with open("lens/runs/REPLAY-BUFFER.json", "w") as f:
        json.dump({"rows": res, "summary": summary, "seeds": SEEDS, "arms": [a[0] for a in ARMS],
                   "steps": [STEPS_A, STEPS_B], "lr": LR, "batch": BATCH}, f, indent=1)
    print("\nsaved lens/runs/REPLAY-BUFFER.json")


if __name__ == "__main__":
    main()
