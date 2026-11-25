"""DO THE NEW NAMES SURVIVE THE THREE-STEP TEST? A name is a claim, so each new one gets falsified.

The concept-vocabulary run named 94 of 256 units (36.7%, up from 10.9%) by measuring 24 properties instead of 6. Naming more
units only counts as progress if the new names are real, so the four biggest new labels go through the same three-step test:
exact examples fire, FRESH examples of the same concept fire, other concepts stay quiet.
"""
import json
import os
import time

import numpy as np

import exp_trace_carry as etc
from lens.patterns import honesty_test

NEW = {
    "both_units_zero":          lambda a, b: (a % 10) == 0 and (b % 10) == 0,
    "units_sum_15_or_more":     lambda a, b: (a % 10 + b % 10) >= 15,
    "result_below_150":         lambda a, b: (a + b) < 150,
    "four_digits_sum_15_plus":  lambda a, b: (a // 10 + a % 10 + b // 10 + b % 10) >= 15,
    "units_sum_below_5":        lambda a, b: (a % 10 + b % 10) < 5,
}


def main():
    print("=== VERIFYING THE NEW NAMES %s ===" % time.strftime("%Y-%m-%d %H:%M:%S"))
    probe = [(int(a), int(b)) for a, b, _, _ in etc.sample(3, 300, np.random.default_rng(7))] + \
            [(int(a), int(b)) for a, b, _, _ in etc.sample(1, 300, np.random.default_rng(8))] + \
            [(int(a), int(b)) for a, b, _, _ in etc.sample(2, 300, np.random.default_rng(9))]
    net = etc.Net(3, seed=7)
    z = np.load("lens/runs/PATTERN-MODEL.npz")
    for k in net.p:
        net.p[k] = etc.xp.asarray(z[k])
    rows, passed = [], 0
    for name, fn in NEW.items():
        h = honesty_test(net, name, fn, probe)
        rows.append(h)
        if h.get("status") == "TESTED":
            ok = h["is_concept_not_lookup"]
            passed += int(ok)
            print("  %-24s unit %3d | exact %5.1f%%  FRESH %5.1f%%  quiet %5.1f%%  -> %s"
                  % (name, h["unit"], 100 * h["a_exact_examples_fire"], 100 * h["b_fresh_examples_fire"],
                     100 * h["c_other_concepts_quiet"], "CONCEPT" if ok else "NOT a concept"))
        else:
            print("  %-24s %s (%s)" % (name, h["status"], h.get("reason", "")))
    print()
    print("  %d of %d new names survive all three steps" % (passed, len(NEW)))
    os.makedirs("lens/runs", exist_ok=True)
    with open("lens/runs/NEW-NAMES-VERIFIED.json", "w") as f:
        json.dump({"results": rows, "passed": passed, "tested": len(NEW)}, f, indent=1)
    print("\nsaved lens/runs/NEW-NAMES-VERIFIED.json")


if __name__ == "__main__":
    main()
