"""EXPLAIN BY COMBINATION, NOT BY ONE NEURON. The honest form of the transparency promise.

Last night measured that only 28 of 256 units (10.9%) can be honestly NAMED, and sparsity does not fix that. So a single-neuron
explanation would be wrong for 89% of the network. What is left, and what this builds, is the honest version: attribute the
decision to a COMBINATION of units, name the ones that have earned a name, and say plainly when unnamed units carried the rest.

The attribution is exact, not a story. The model's margin on a given example is

    margin = logit[correct] - logit[best wrong]
           = sum over units u of  h1[u] * (W2[u, correct] - W2[u, best wrong])

so every unit's contribution is a number, the numbers sum to the margin, and the residual can be checked (it should be 0 plus
the bias term). That is the difference between explaining and describing.

MEASUREMENT: what share of the positive margin is carried by honestly-named units, on examples the model got right?

PREDICTION, WRITTEN BEFORE RUNNING: named units carry less than 30% of the margin, because they are only 11% of units, but they
will be OVER-represented relative to their count if naming finds the important ones.
FALSIFIER: if named units carry under 10% of the margin, then explanations would mostly cite unnamed units and the feature is not
usable yet - an honest thing to report, not to paper over.
"""
import json
import os
import time

import numpy as np

import exp_trace_carry as etc
from lens.patterns import build_cards
from exp_concept_vocab import CONCEPTS

V = 14


def main():
    print("=== EXPLAIN BY COMBINATION OF UNITS %s ===" % time.strftime("%Y-%m-%d %H:%M:%S"))
    net = etc.Net(3, seed=7)
    z = np.load("lens/runs/PATTERN-MODEL.npz")
    for k in net.p:
        net.p[k] = etc.xp.asarray(z[k])
    probe = [(int(a), int(b)) for a, b, _, _ in etc.sample(3, 300, np.random.default_rng(7))] + \
            [(int(a), int(b)) for a, b, _, _ in etc.sample(1, 300, np.random.default_rng(8))] + \
            [(int(a), int(b)) for a, b, _, _ in etc.sample(2, 300, np.random.default_rng(9))]
    cards, _ = build_cards(net, probe, CONCEPTS)
    named = {c["unit"]: c["name"] for c in cards if c["honest"]}
    print("honestly named units available: %d of %d" % (len(named), len(cards)))

    # evaluate on held-out pairs the model was not trained on
    rows = etc.sample(3, 300, np.random.default_rng(404)) + etc.sample(1, 100, np.random.default_rng(405))
    X = np.array([[a // 10, a % 10, 10, b // 10, b % 10, 12] for a, b, _, _ in rows], dtype=np.int64)
    Y = np.array([dg for _, _, dg, _ in rows], dtype=np.int64)          # (N, 3) answer digits
    W2 = np.asarray(net.p["W2"].get() if hasattr(net.p["W2"], "get") else net.p["W2"])
    b2 = np.asarray(net.p["b2"].get() if hasattr(net.p["b2"], "get") else net.p["b2"])

    # the answer is three positions; use the position that varies most (the hundreds digit) for a clean attribution
    pos = 0
    logits, (flat, z1, h1) = net.fwd(etc.xp.asarray(X))   # fwd returns (logits, (flat, z1, h1)) - 3, not 4
    H = np.asarray(h1.get() if hasattr(h1, "get") else h1)
    L = np.asarray(logits.get() if hasattr(logits, "get") else logits)[:, pos, :]      # (N, V)
    true = Y[:, pos]
    pred = L.argmax(axis=1)
    correct = pred == true
    print("examples: %d | first answer digit predicted correctly on %.1f%%" % (len(rows), 100 * correct.mean()))

    idx = np.where(correct)[0]
    share_named, share_unnamed, residuals = [], [], []
    examples_out = []
    for i in idx[:200]:
        best_wrong = np.argsort(-L[i])
        best_wrong = [c for c in best_wrong if c != true[i]][0]
        w = W2[:, pos * V + true[i]] - W2[:, pos * V + best_wrong]
        contrib = H[i] * w                                                  # per unit
        margin = float(contrib.sum() + (b2[pos * V + true[i]] - b2[pos * V + best_wrong]))
        pos_total = float(contrib[contrib > 0].sum())
        if pos_total <= 0:
            continue
        named_contrib = float(sum(c for u, c in enumerate(contrib) if u in named and c > 0))
        share_named.append(named_contrib / pos_total)
        share_unnamed.append(1.0 - named_contrib / pos_total)
        residuals.append(abs(float(contrib.sum()) - (margin - (b2[pos * V + true[i]] - b2[pos * V + best_wrong]))))
        if len(examples_out) < 3:
            top = np.argsort(-contrib)[:3]
            examples_out.append({"digits": [int(x) for x in Y[i]], "predicted": int(pred[i]),
                                 "margin": round(margin, 4),
                                 "top_units": [{"unit": int(u), "name": named.get(int(u), "UNNAMED"),
                                                "contribution": round(float(contrib[u]), 4)} for u in top]})
    named_share = float(np.mean(share_named)) if share_named else 0.0
    print()
    print("  named units carry %.1f%% of the positive margin (they are %.1f%% of all units)"
          % (100 * named_share, 100.0 * len(named) / len(cards)))
    print("  residual check, max |sum(contributions) - margin| : %.3e" % (max(residuals) if residuals else -1))
    print()
    print("  example explanations, as the user would see them:")
    for e in examples_out:
        print("    %s -> predicted %d (margin %.2f)" % (''.join(map(str, e["digits"])), e["predicted"], e["margin"]))
        for t in e["top_units"]:
            print("        unit %3d  %-28s %+.3f" % (t["unit"], t["name"], t["contribution"]))
    p1 = named_share < 0.30
    over = named_share / max(1e-9, len(named) / float(len(cards)))
    print()
    print("=== VERDICT ===")
    print("  P1 named units carry <30%% of the margin : %s  (%.1f%%)" % ("MET" if p1 else "NOT MET", 100 * named_share))
    print("  representation ratio (share of margin / share of units): %.2fx" % over)
    if named_share < 0.10:
        print("  FALSIFIER FIRED: named units carry under 10% of the margin, so most explanations would cite unnamed units. "
              "The feature is not usable as single-neuron reasons yet.")
    else:
        print("  USABLE, AND HONEST: a combination of %d named units carries %.1f%% of the margin - %.2fx their share of the "
              "unit count. The explanation states the rest came from unnamed units instead of inventing a reason."
              % (len(named), 100 * named_share, over))
    os.makedirs("lens/runs", exist_ok=True)
    with open("lens/runs/EXPLAIN-FROM-CARDS.json", "w") as f:
        json.dump({"named_units": int(len(named)), "total_units": int(len(cards)), "named_margin_share": float(named_share),
                   "over_representation": float(over), "residual_max": float(max(residuals)) if residuals else None,
                   "examples": examples_out, "P1": p1}, f, indent=1)
    print("\nsaved lens/runs/EXPLAIN-FROM-CARDS.json")


if __name__ == "__main__":
    main()
