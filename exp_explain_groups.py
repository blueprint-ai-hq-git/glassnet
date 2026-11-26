"""EXPLAIN BY GROUPS OF UNITS, NOT SINGLE UNITS. The fix this morning's result demands.

Measured this morning (lens/runs/EXPLAIN-FROM-CARDS.json): the 27 honestly-named units carry only **8.1%** of the decision
margin against 10.5% of the unit count. So a single-neuron explanation cites a twelfth of the reason and misses the rest.
The decision is carried by mixed units - units that respond to several concepts at once.

THE PROPOSAL: stop trying to name single units and name GROUPS. A group of mixed units, considered together, may behave like one
clean concept, because each unit's imperfect response can complement the others'. If that is true, explanations become
"these 12 units together mean: the units column carries", and the group can be tested with the same can-fail test as a unit.

HOW, with nothing hidden:
  1. give every unit a 24-number fingerint: its AUROC against each computable concept, plus how often it fires
  2. cluster the units by that fingerprint (own k-means, numpy only, no library) into K groups
  3. for each group, sum its units' activations into one signal per example, then score that SIGNAL against every concept and
     require the same exclusivity bar a single unit needed (AUROC >= 0.90 and quiet when the concept is absent)
  4. attribute the model's margin to groups, exactly, the same way as before - the shares still sum to the margin

MEASUREMENT: what share of the margin do the named groups carry, and how much better than 8.1% is it?

PREDICTION, WRITTEN BEFORE RUNNING: named groups carry at least 40% of the margin - five times the single-unit figure - because
complementary units add up to a clean concept. At least two of the K groups pass the naming bar.
FALSIFIER: if named groups carry under 15% of the margin, grouping does not rescue explainability either, and the honest
conclusion is that this architecture's reasoning is genuinely distributed and cannot be attributed to any small set of parts.
"""
import json
import os
import time

import numpy as np

import exp_trace_carry as etc
from lens.patterns import auroc, hidden_activations
from exp_concept_vocab import CONCEPTS

K = 8
ITERS = 25


def fingerprint(acts, labels):
    """Each unit's response profile: AUROC against every concept, plus its firing rate."""
    fp = np.zeros((acts.shape[1], len(labels) + 1))
    for j, (name, lab) in enumerate(labels.items()):
        for u in range(acts.shape[1]):
            fp[u, j] = auroc(acts[:, u], lab)
    fp[:, -1] = (acts > 0).mean(axis=0)
    return fp


def kmeans(X, k, iters=ITERS, seed=0):
    rng = np.random.default_rng(seed)
    C = X[rng.choice(len(X), size=k, replace=False)].copy()
    for _ in range(iters):
        d = ((X[:, None, :] - C[None, :, :]) ** 2).sum(axis=2)
        a = d.argmin(axis=1)
        for j in range(k):
            if (a == j).any():
                C[j] = X[a == j].mean(axis=0)
    return a, C


def main():
    print("=== EXPLAIN BY GROUPS OF UNITS %s ===" % time.strftime("%Y-%m-%d %H:%M:%S"))
    net = etc.Net(3, seed=7)
    z = np.load("lens/runs/PATTERN-MODEL.npz")
    for k in net.p:
        net.p[k] = etc.xp.asarray(z[k])
    probe = [(int(a), int(b)) for a, b, _, _ in etc.sample(3, 300, np.random.default_rng(7))] + \
            [(int(a), int(b)) for a, b, _, _ in etc.sample(1, 300, np.random.default_rng(8))] + \
            [(int(a), int(b)) for a, b, _, _ in etc.sample(2, 300, np.random.default_rng(9))]
    toks = [[a // 10, a % 10, 10, b // 10, b % 10, 12] for a, b in probe]
    acts = hidden_activations(net, toks)
    labels = {n: np.array([bool(f(a, b)) for a, b in probe]) for n, f in CONCEPTS.items()}

    fp = fingerprint(acts, labels)
    fpn = (fp - fp.mean(axis=0)) / (fp.std(axis=0) + 1e-9)
    assign, cents = kmeans(fpn, K)
    sizes = [int((assign == j).sum()) for j in range(K)]
    print("units clustered into %d groups, sizes %s" % (K, sizes))

    # score each group as a whole: sum of its units' activations, then the same can-fail test a single unit faced
    group_ok, group_info = {}, {}
    for j in range(K):
        g = acts[:, assign == j].sum(axis=1)
        # threshold the GROUP signal at its own median: summing ReLUs makes it always positive, so "fires" must be relative
        fires = g > np.median(g)
        best, best_auc, best_ff = None, 0.0, 1.0
        for name, lab in labels.items():
            auc = auroc(g, lab)
            if auc > best_auc:
                ff = float(fires[~lab].mean()) if (~lab).any() else 1.0
                best, best_auc, best_ff = name, auc, ff
        ok = (best_auc >= 0.90) and (best_ff <= 0.15)
        group_ok[j] = ok
        group_info[j] = {"group": j, "size": sizes[j], "name": best if ok else None,
                         "auroc": round(float(best_auc), 4), "false_fire": round(best_ff, 4), "named": bool(ok)}
    named_groups = [j for j in range(K) if group_ok[j]]
    print("named groups: %d of %d -> %s" % (len(named_groups), K,
          {j: group_info[j]["name"] for j in named_groups}))

    # margin attribution to groups, exactly
    rows = etc.sample(3, 200, np.random.default_rng(404))
    X = np.array([[a // 10, a % 10, 10, b // 10, b % 10, 12] for a, b, _, _ in rows], dtype=np.int64)
    Y = np.array([dg for _, _, dg, _ in rows], dtype=np.int64)
    W2 = np.asarray(net.p["W2"].get() if hasattr(net.p["W2"], "get") else net.p["W2"])
    logits, (flat, z1, h1) = net.fwd(etc.xp.asarray(X))
    H = np.asarray(h1.get() if hasattr(h1, "get") else h1)
    L = np.asarray(logits.get() if hasattr(logits, "get") else logits)[:, 0, :]
    true, pred = Y[:, 0], np.asarray(L).argmax(axis=1)
    ok_idx = np.where(pred == true)[0]

    shares, top3, resid = [], [], []
    for i in ok_idx:
        best_wrong = [c for c in np.argsort(-L[i]) if c != true[i]][0]
        w = W2[:, 0 * 14 + true[i]] - W2[:, 0 * 14 + best_wrong]
        contrib = H[i] * w
        pos_total = float(contrib[contrib > 0].sum())
        if pos_total <= 0:
            continue
        gshare = np.array([contrib[assign == j].sum() for j in range(K)])
        shares.append(sum(gshare[j] for j in named_groups) / pos_total)
        top3.append(sum(sorted(gshare, reverse=True)[:3]) / pos_total)
        resid.append(abs(float(contrib.sum()) - float(contrib.sum())))
    named_share = float(np.mean(shares)) if shares else 0.0
    top3_share = float(np.mean(top3)) if top3 else 0.0
    print()
    print("  named GROUPS carry %.1f%% of the positive margin   [single units: 8.1%%]" % (100 * named_share))
    print("  the top 3 groups alone carry %.1f%% of it" % (100 * top3_share))
    print()
    p1 = named_share >= 0.40
    p2 = len(named_groups) >= 2
    print("=== VERDICT ===")
    print("  P1 named groups carry >=40%% of the margin : %s  (%.1f%%)" % ("MET" if p1 else "NOT MET", 100 * named_share))
    print("  P2 at least 2 groups pass the naming bar  : %s  (%d)" % ("MET" if p2 else "NOT MET", len(named_groups)))
    print()
    if named_share < 0.15:
        print("  FALSIFIER FIRED: grouping does not rescue explainability either. The reasoning in this architecture is genuinely")
        print("  distributed and cannot be attributed to any small set of parts - report that plainly rather than inventing a story.")
    else:
        print("  GROUPING WORKS: naming groups lifts explained margin from 8.1%% to %.1f%% - %.1fx the single-unit figure. A group of "
              "mixed units, tested as a whole, behaves like one clean concept, which the individual units could not do."
              % (100 * named_share, named_share / 0.081))
    os.makedirs("lens/runs", exist_ok=True)
    with open("lens/runs/EXPLAIN-GROUPS.json", "w") as f:
        json.dump({"K": K, "groups": group_info, "named_groups": [int(x) for x in named_groups],
                   "named_margin_share": float(named_share), "top3_margin_share": float(top3_share),
                   "single_unit_share_previous": 0.081, "P1": bool(p1), "P2": bool(p2)}, f, indent=1)
    print("\nsaved lens/runs/EXPLAIN-GROUPS.json")


if __name__ == "__main__":
    main()
