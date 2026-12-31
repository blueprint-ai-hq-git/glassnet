#!/usr/bin/env python3
"""merge_feature_names.py - 2026-12-31: one names table for explain().

Sources (same checkpoint lens/runs/roll-ANSCOVK2048-100M/best.pt, 2000 x 128 tokens, 1000 name
windows + 1000 held-out check windows).  A feature is READ when it is among the N strongest of
the token (pre-activation rank), N = 8 / 16 / 64 / 2048 (2048 = the model's own top-k):
  CTX-FEATURE-NAMES-BIG8.json   - sharpest
  CTX-FEATURE-NAMES-BIG16.json
  CTX-FEATURE-NAMES-BIG64.json
  CTX-FEATURE-NAMES-BIG.json    - dense (the model's own k)
Merge rule: the sharpest name wins (8 > 16 > 64 > 2048); a feature keeps the first name found.
Output: lens/runs/CTX-FEATURE-NAMES-MERGED.json  (schema identical to CTX-FEATURE-LIFT.json:
{"per_layer": {"0": [{"feature":..,"token_str":..,"lift":..,"check_share":..,...}]}})
"""
import json
import os

ROOT = "lens/runs/"
SOURCES = [("top8", "CTX-FEATURE-NAMES-BIG8.json", 0),
           ("top16", "CTX-FEATURE-NAMES-BIG16.json", 0),
           ("top64", "CTX-FEATURE-NAMES-BIG64.json", 0),
           ("top8-prev", "CTX-FEATURE-NAMES-BIG8-PREV.json", -1),
           ("top8-next", "CTX-FEATURE-NAMES-BIG8-NEXT.json", 1),
           ("top2048", "CTX-FEATURE-NAMES-BIG.json", 0)]
SHIFT_OF = {tag: sh for tag, _, sh in SOURCES}
tables = []
for tag, fn, sh in SOURCES:
    p = ROOT + fn
    if os.path.exists(p):
        tables.append((tag, json.load(open(p))))
    else:
        print("missing (skipped):", p)

out = {"source": "merge " + "+".join(t for t, _ in tables) +
                 " on roll-ANSCOVK2048-100M/best.pt, 2000x128 tokens",
       "per_layer": {}, "summary": {}}
per = {}
for li in map(str, range(8)):
    m = {}
    for tag, tab in reversed(tables):          # weakest first, sharpest overwrites
        for r in tab.get(li, []):
            m[int(r["feature"])] = dict(r, which=tag, shift=SHIFT_OF[tag])
    rows = sorted(m.values(), key=lambda r: (-r["lift"], r["feature"]))
    out["per_layer"][li] = rows
    per[li] = {"named": len(rows)}
    for tag, _ in tables:
        per[li][tag] = sum(1 for r in rows if r["which"] == tag)
out["summary"] = {"per_layer": per,
                  "named_total": sum(v["named"] for v in per.values()),
                  "of": 49152}
json.dump(out, open(ROOT + "CTX-FEATURE-NAMES-MERGED.json", "w"), indent=1)
print("merged named %d of %d (%.1f%%) | per layer %s"
      % (out["summary"]["named_total"], out["summary"]["of"],
         100.0 * out["summary"]["named_total"] / out["summary"]["of"], per))
