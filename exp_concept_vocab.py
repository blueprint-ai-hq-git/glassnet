"""IS THE CONCEPT VOCABULARY THE CAP ON NAMING? 6 concepts gave 11% of units a name. Try 24.

The pattern-card run (lens/runs/PATTERN-CARDS.json) named 28 of 256 units and the reason was structural: a unit can only be
named if we can COMPUTE a candidate concept to test it against, so the number of names is capped by how many concepts we can
measure - six in that run. If that reading is right, a bigger concept list must raise the named fraction on the SAME trained
model, with no retraining at all.

This uses the cached weights from that run (lens/runs/PATTERN-MODEL.npz), so the model is identical and only the concept list
changes. That makes it a controlled test of one variable.

PREDICTION, WRITTEN BEFORE RUNNING: named fraction rises from 28 units (10.9%) to at least 77 units (30%), because units that
scored 0.85-0.90 against the six old concepts will find a concept they actually match.
FALSIFIER: if the named fraction stays under 15%, the concept list is NOT the cap - the units encode things no simple
computable property expresses, and the limiting factor is somewhere else.
"""
import json
import os
import time
from collections import Counter

import numpy as np

import exp_trace_carry as etc
from lens.patterns import build_cards

CONCEPTS = {
    "units_carry":                  lambda a, b: (a % 10 + b % 10) >= 10,
    "tens_carry":                   lambda a, b: etc.klass(a, b) == 3,
    "no_carry_at_all":              lambda a, b: etc.klass(a, b) == 1,
    "units_sum_exactly_10":         lambda a, b: (a % 10 + b % 10) == 10,
    "units_sum_below_5":            lambda a, b: (a % 10 + b % 10) < 5,
    "units_sum_15_or_more":         lambda a, b: (a % 10 + b % 10) >= 15,
    "units_sum_is_9":               lambda a, b: (a % 10 + b % 10) == 9,
    "tens_sum_is_9":                lambda a, b: (a // 10 + b // 10) == 9,
    "result_reaches_100":           lambda a, b: (a + b) >= 100,
    "result_below_150":             lambda a, b: (a + b) < 150,
    "result_is_200_plus":           lambda a, b: (a + b) >= 200,
    "a_tens_greater_than_b_tens":   lambda a, b: (a // 10) > (b // 10),
    "a_tens_less_than_b_tens":      lambda a, b: (a // 10) < (b // 10),
    "a_units_greater_than_b_units": lambda a, b: (a % 10) > (b % 10),
    "a_units_less_than_b_units":    lambda a, b: (a % 10) < (b % 10),
    "a_greater_than_b":             lambda a, b: a > b,
    "a_units_is_zero":              lambda a, b: (a % 10) == 0,
    "b_units_is_zero":              lambda a, b: (b % 10) == 0,
    "both_units_zero":              lambda a, b: (a % 10) == 0 and (b % 10) == 0,
    "a_is_multiple_of_10":          lambda a, b: a % 10 == 0,
    "b_is_multiple_of_10":          lambda a, b: b % 10 == 0,
    "units_carry_but_tens_not":     lambda a, b: (a % 10 + b % 10) >= 10 and etc.klass(a, b) != 3,
    "units_digits_equal":           lambda a, b: (a % 10) == (b % 10),
    "four_digits_sum_15_plus":      lambda a, b: (a // 10 + a % 10 + b // 10 + b % 10) >= 15,
}


def main():
    print("=== CONCEPT VOCABULARY AS THE CAP ON NAMING %s ===" % time.strftime("%Y-%m-%d %H:%M:%S"))
    print("concepts tested: %d (the previous run had 6)" % len(CONCEPTS))
    probe = [(int(a), int(b)) for a, b, _, _ in etc.sample(3, 300, np.random.default_rng(7))] + \
            [(int(a), int(b)) for a, b, _, _ in etc.sample(1, 300, np.random.default_rng(8))] + \
            [(int(a), int(b)) for a, b, _, _ in etc.sample(2, 300, np.random.default_rng(9))]
    net = etc.Net(3, seed=7)
    z = np.load("lens/runs/PATTERN-MODEL.npz")
    for k in net.p:
        net.p[k] = etc.xp.asarray(z[k])
    print("loaded the SAME cached weights as the 6-concept run - only the concept list changed")
    print()
    cards, _ = build_cards(net, probe, CONCEPTS)
    honest = [c for c in cards if c["honest"]]
    pct = 100.0 * len(honest) / len(cards)
    print("  units %d | named %d (%.1f%%) | UNNAMED %d   [6-concept run: 28 named, 10.9%%]"
          % (len(cards), len(honest), pct, len(cards) - len(honest)))
    print("  names now in use: %s" % dict(Counter(c["name"] for c in honest)))
    print()
    print("  top six cards:")
    for c in sorted(honest, key=lambda z: -z["auroc"])[:6]:
        print("    unit %3d -> %-28s AUROC %.3f  fires %.1f%%" % (c["unit"], c["name"], c["auroc"], 100 * c["fire_rate"]))
    print()
    print("  still UNNAMED, highest scorers (no friendly label invented for them):")
    for c in sorted([c for c in cards if not c["honest"]], key=lambda z: -z["auroc"])[:4]:
        print("    unit %3d -> UNNAMED  best %.3f (%s)  fires %.1f%%"
              % (c["unit"], c["auroc"], c["runner_up"][0][1], 100 * c["fire_rate"]))
    print()
    p1 = len(honest) >= 0.30 * len(cards)
    print("=== VERDICT ===")
    print("  P1 named fraction >= 30%% : %s  (%.1f%%, was 10.9%% with 6 concepts)" % ("MET" if p1 else "NOT MET", pct))
    if pct < 15.0:
        print("\n  FALSIFIER FIRED: a 4x bigger concept list did not raise naming, so the concept list is NOT the cap. The units "
              "encode properties no simple computable test expresses, and the limit is elsewhere.")
    elif p1:
        print("\n  THE CONCEPT VOCABULARY WAS THE CAP: naming rose from 10.9%% to %.1f%% on the identical model, purely by measuring "
              "more properties. Transparency scales with how many concepts we can compute and test - not with model size, and "
              "not with cleverer labelling." % pct)
    else:
        print("\n  PARTIAL: naming rose from 10.9%% to %.1f%%, short of the 30%% predicted. Recorded as a partial result." % pct)
    os.makedirs("lens/runs", exist_ok=True)
    with open("lens/runs/CONCEPT-VOCAB.json", "w") as f:
        json.dump({"concepts": len(CONCEPTS), "units": len(cards), "named": len(honest), "named_pct": pct,
                   "previous_named": 28, "previous_pct": 10.9, "P1": p1,
                   "cards_top": sorted(honest, key=lambda z: -z["auroc"])[:30]}, f, indent=1)
    print("\nsaved lens/runs/CONCEPT-VOCAB.json")


if __name__ == "__main__":
    main()
