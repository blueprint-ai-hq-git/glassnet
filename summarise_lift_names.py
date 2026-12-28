#!/usr/bin/env python3
"""summarise_lift_names.py - how many features get an HONEST name?

Reads lens/runs/CTX-FEATURE-LIFT.json and asks, for each layer:
  - how many features were named at all (they fired >= minfires)
  - how many names are STABLE: the held-out check share of the name token is at least
    half the in-sample p(token|fires)   -> the name is not a coincidence of the sample
  - how many features with a stable name are "useful": lift >= 5
Prints a per-layer table + writes lens/runs/CTX-FEATURE-LIFT-SUMMARY.json
"""
import json

L = json.load(open("lens/runs/CTX-FEATURE-LIFT.json"))
out = {}
for li, rows in L["per_layer"].items():
    named = len(rows)
    stable = [r for r in rows if r["p_token_given_feature"] > 0.05
              and r["check_share"] >= 0.5 * r["p_token_given_feature"]]
    strong = [r for r in stable if r["lift"] >= 5]
    out[li] = {"in_table": named, "stable": len(stable), "stable_lift5": len(strong),
               "examples": [r["token_str"] for r in stable[:8]]}
    print("L%-2s in-table %3d | stable %2d | stable & lift>=5 %2d | e.g. %s"
          % (li, named, len(stable), len(strong),
             ", ".join("%r#%d" % (r["token_str"], r["feature"]) for r in stable[:6])))
json.dump(out, open("lens/runs/CTX-FEATURE-LIFT-SUMMARY.json", "w"), indent=1)
print("\nnote: in-table = features that got a name at all (the name token covers >= 10 % of its"
      " firings); stable = the held-out check share is at least half the in-sample share;"
      " lift is P(token|feature)/P(token) in the corpus.")
