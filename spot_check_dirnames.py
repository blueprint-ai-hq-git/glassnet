#!/usr/bin/env python3
"""spot_check_dirnames.py - eyeball the direction-name agreement (bug check)."""
import json

L = json.load(open("lens/runs/CTX-FEATURE-LIFT.json"))
D = json.load(open("lens/runs/CTX-FEATURE-DIR.json"))
for li in ("0", "1", "4"):
    rows = [r for r in L["per_layer"][li] if r["p_token_given_feature"] > 0.05
            and r["check_share"] >= 0.5 * r["p_token_given_feature"]][:6]
    print("=== L%s ===" % li)
    for r in rows:
        f = int(r["feature"])
        d = D["per_layer"][li][f]
        print("  feature #%-5d lift name %-14r (p %.2f, check %.2f, lift %.1f)"
              % (f, r["token_str"], r["p_token_given_feature"], r["check_share"], r["lift"]))
        print("      READ  %s" % [(t[1], t[2]) for t in d["read"]])
        print("      WRITE %s" % [(t[1], t[2]) for t in d["write"]])
