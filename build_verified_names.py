#!/usr/bin/env python3
"""build_verified_names.py - 2026-12-31: keep only the names that survived FRESH text.

Input:
  lens/runs/CTX-FEATURE-NAMES-MERGED.json          (42,636 named, sharpest source wins)
  lens/runs/NAMES-FRESH-VERIFY-LEVEL-ALL.json      (fresh-text check of ALL of them, each at its
      own reading level, 400 windows x 128 = 51,200 tokens from rows NOT in the naming corpus)
Output:
  lens/runs/CTX-FEATURE-NAMES-VERIFIED.json        (per_layer lists, schema of the merged table
      plus "verified": true, "fresh_share": the measured share on fresh text)
Rule: keep the name when it fired on fresh text AND fresh_share >= 0.5 * p_token_given_feature
(the same "survived" rule as verify_names_level.py). Everything else is NOT named any more.
"""
import json

ROOT = "lens/runs/"
merged = json.load(open(ROOT + "CTX-FEATURE-NAMES-MERGED.json"))
ver = json.load(open(ROOT + "NAMES-FRESH-VERIFY-LEVEL-ALL.json"))
pf = ver["per_feature"]

out = {"source": merged.get("source"),
       "verified_by": "verify_names_level.py / NAMES-FRESH-VERIFY-LEVEL-ALL.json "
                      "(51,200 fresh tokens; per-feature own level)",
       "per_layer": {}, "summary": {}}
tot_named = tot_ver = 0
for li in map(str, range(8)):
    vmap = {int(r["feature"]): r for r in pf.get(li, [])}
    rows = []
    for r in merged["per_layer"].get(li, []):
        f = int(r["feature"])
        v = vmap.get(f)
        if v and v.get("survived"):
            rows.append(dict(r, verified=True, fresh_share=v.get("share"),
                             fresh_fires=v.get("fires")))
    out["per_layer"][li] = rows
    tot_named += len(merged["per_layer"].get(li, []))
    tot_ver += len(rows)
    print("L%s named %d -> verified %d" % (li, len(merged["per_layer"].get(li, [])), len(rows)))
out["summary"] = {"named_candidates": tot_named, "verified": tot_ver, "of": 49152,
                  "verified_share": round(tot_ver / 49152, 4)}
json.dump(out, open(ROOT + "CTX-FEATURE-NAMES-VERIFIED.json", "w"), indent=1)
print("VERIFIED %d of %d named candidates | %.1f%% of 49,152"
      % (tot_ver, tot_named, 100.0 * tot_ver / 49152))
