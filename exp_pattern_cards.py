"""PATTERN CARDS ON A REAL MODEL: name every unit, then try to break every name.

Yahya approved the pattern-wise approach. This is it, measured on a model that actually learned the task rather than on a
toy: train on stratified coverage (lens/coverage.py), give every hidden unit a card, and run the three-step honesty test on
each name. The point is not to produce pretty labels - it is to find out how many units can survive being named at all, and
to report the ones that cannot as UNNAMED with their numbers.

PREDICTIONS, WRITTEN BEFORE RUNNING:
  P1 at least 60% of units can be given an honest name at AUROC >= 0.90, because the task has few real concepts and the model
     needs them
  P2 at least one unit passes the FULL three-step test (fires on exact examples, fires on FRESH examples of the same concept,
     quiet on other concepts) - that is the difference between a concept and a lookup
  P3 some units fail the fresh-example step while passing the exact-example step: memorisation that a one-step test would
     have labelled as understanding
FALSIFIER: if no unit passes the three-step test, the names are decoration and the pattern-card idea fails on this model.
"""
import json
import os
import time

import numpy as np

import exp_trace_carry as etc
from lens.patterns import build_cards, honesty_test

CONCEPTS = {
    "units_carry": lambda a, b: (a % 10 + b % 10) >= 10,
    "tens_carry": lambda a, b: etc.klass(a, b) == 3,
    "no_carry_at_all": lambda a, b: etc.klass(a, b) == 1,
    "units_sum_is_exactly_10": lambda a, b: (a % 10 + b % 10) == 10,
    "result_reaches_100": lambda a, b: (a + b) >= 100,
    "a_tens_greater_than_b_tens": lambda a, b: (a // 10) > (b // 10),
}


def main():
    print("=== PATTERN CARDS + HONESTY TESTS %s ===" % time.strftime("%Y-%m-%d %H:%M:%S"))
    rng = np.random.default_rng(1234)
    tr = etc.sample(1, 2000, rng) + etc.sample(2, 2000, rng) + etc.sample(3, 1600, rng)
    probe = [(int(a), int(b)) for a, b, _, _ in etc.sample(3, 300, np.random.default_rng(7))] + \
            [(int(a), int(b)) for a, b, _, _ in etc.sample(1, 300, np.random.default_rng(8))] + \
            [(int(a), int(b)) for a, b, _, _ in etc.sample(2, 300, np.random.default_rng(9))]
    net = etc.Net(3, seed=7)
    ck = "lens/runs/PATTERN-MODEL.npz"
    if os.path.exists(ck):
        z = np.load(ck)
        for k in net.p:
            net.p[k] = etc.xp.asarray(z[k])
        print("loaded cached model from %s (no retrain)" % ck)
        t0 = time.time()
    else:
        print("training on stratified coverage: %d examples, %d steps" % (len(tr), etc.STEPS))
        t0 = time.time()
        etc.train(net, tr, seed=7)
        os.makedirs("lens/runs", exist_ok=True)
        np.savez(ck, **{k: np.asarray(v.get() if hasattr(v, "get") else v) for k, v in net.p.items()})
        print("saved weights to %s" % ck)
    acc = net.acc(etc.sample(3, 400, np.random.default_rng(55)))
    print("  trained in %.0fs, held-out tens-carry accuracy %.1f%%" % (time.time() - t0, 100 * acc))
    print()
    cards, acts = build_cards(net, probe, CONCEPTS)
    honest = [c for c in cards if c["honest"]]
    unnamed = [c for c in cards if not c["honest"]]
    print("  units: %d total | named %d (%.0f%%) | UNNAMED %d"
          % (len(cards), len(honest), 100.0 * len(honest) / len(cards), len(unnamed)))
    from collections import Counter
    print("  names: %s" % dict(Counter(c["name"] for c in honest)))
    print("  best three cards:")
    for c in sorted(honest, key=lambda z: -z["auroc"])[:3]:
        print("    unit %3d -> %-26s AUROC %.3f  fires %.1f%% of inputs" % (c["unit"], c["name"], c["auroc"], 100 * c["fire_rate"]))
    print("  two UNNAMED units, with their real numbers (no friendly label):")
    for c in sorted(unnamed, key=lambda z: -z["auroc"])[:2]:
        print("    unit %3d -> UNNAMED  best AUROC %.3f (%s)  fires %.1f%%" % (c["unit"], c["auroc"], c["runner_up"][0][1], 100 * c["fire_rate"]))
    print()
    print("=== HONESTY TESTS: concept or lookup? ===")
    results = []
    for name, fn in CONCEPTS.items():
        h = honesty_test(net, name, fn, probe)
        results.append(h)
        if h["status"] == "TESTED":
            print("  %-26s unit %3d | exact %.1f%%  FRESH %.1f%%  other-quiet %.1f%%  -> %s"
                  % (name, h["unit"], 100 * h["a_exact_examples_fire"], 100 * h["b_fresh_examples_fire"],
                     100 * h["c_other_concepts_quiet"], "CONCEPT" if h["is_concept_not_lookup"] else "NOT a concept"))
        else:
            print("  %-26s %s (%s)" % (name, h["status"], h.get("reason", "")))
    print()
    p1 = len(honest) >= 0.60 * len(cards)
    p2 = any(h.get("is_concept_not_lookup") for h in results)
    p3 = any(h.get("status") == "TESTED" and h["b_fresh_examples_fire"] < 0.8 for h in results)
    print("=== VERDICT ===")
    print("  P1 >=60%% of units nameable          : %s  (%.0f%%)" % ("MET" if p1 else "NOT MET", 100.0 * len(honest) / len(cards)))
    print("  P2 at least one full CONCEPT pass   : %s" % ("MET" if p2 else "NOT MET"))
    print("  P3 some names fail the FRESH step   : %s" % ("MET" if p3 else "NOT MET"))
    if not p2:
        print("\n  FALSIFIER FIRED: no unit survived the three-step test, so these names are decoration and the pattern-card idea "
              "fails on this model. Reported as a failure.")
    else:
        passing = [h["concept"] for h in results if h.get("is_concept_not_lookup")]
        print("\n  PATTERN CARDS WORK: %d of %d concepts have a unit that survives all three steps (%s). Each of those is a name "
              "that can be shown, tested and reused - and the units that could not survive are labelled UNNAMED rather than given "
              "a friendly guess." % (len(passing), len(CONCEPTS), ", ".join(passing)))
    os.makedirs("lens/runs", exist_ok=True)
    with open("lens/runs/PATTERN-CARDS.json", "w") as f:
        json.dump({"heldout_tens_carry_acc": acc, "units_total": len(cards), "units_named": len(honest),
                   "honesty": results, "cards_sample": sorted(honest, key=lambda z: -z["auroc"])[:20],
                   "predictions": {"P1": p1, "P2": p2, "P3": p3}}, f, indent=1)
    print("\nsaved lens/runs/PATTERN-CARDS.json")


if __name__ == "__main__":
    main()
