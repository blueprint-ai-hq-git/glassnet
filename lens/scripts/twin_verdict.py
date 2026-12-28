#!/usr/bin/env python3
"""twin_verdict.py - binary verdict for the plain control twin (stage 1, 12k steps).

glass reference : lens/runs/roll-CLEAN-100M/speak_meta.json  (dense_day_sft, GlassLayer)
twin            : lens/runs/roll-TWIN-100M/speak_meta.json   (same script/steps/lr/data/seed,
                  ONLY the FFN differs: PlainFFN GELU dense, same shapes)

Pre-written gate (lens/runs/TWIN-PREDICTIONS.txt):
  PARITY       |twin_best - glass_best| <= 0.05
  GLASS WORSE  twin_best < glass_best - 0.05
  GLASS BETTER twin_best > glass_best + 0.05
"""
import json
import os

G = json.load(open("lens/runs/roll-CLEAN-100M/speak_meta.json"))
T = json.load(open("lens/runs/roll-TWIN-100M/speak_meta.json"))


def best_step(meta):
    h = meta.get("hist") or []
    if not h:
        return None
    s, v = min(h, key=lambda t: t[1])
    return {"step": s, "val": v, "n_val_points": len(h)}


gb, tb = float(G["best_val"]), float(T["best_val"])
diff = tb - gb                                    # > 0 -> twin worse -> glass better
if abs(diff) <= 0.05:
    verdict = "PARITY"
elif diff < -0.05:
    verdict = "GLASS WORSE"
else:
    verdict = "GLASS BETTER"

out = {
    "glass": {"best_val": gb, "best": best_step(G), "base_val": G.get("base_val")},
    "twin": {"best_val": tb, "best": best_step(T), "base_val": T.get("base_val")},
    "diff_twin_minus_glass": round(diff, 6),
    "verdict": verdict,
}
json.dump(out, open("lens/runs/TWIN-VERDICT.json", "w"), indent=1)

print("PLAIN CONTROL TWIN vs GLASS - chat line, stage 1 (dense_day_sft, 12000 steps, lr 1e-4)")
print("  glass (GlassLayer): best_val %.5f at step %s  (base %.4f)"
      % (gb, (best_step(G) or {}).get("step"), float(G.get("base_val", float("nan")))))
print("  twin  (PlainFFN)  : best_val %.5f at step %s  (base %.4f)"
      % (tb, (best_step(T) or {}).get("step"), float(T.get("base_val", float("nan")))))
print("  diff (twin - glass) = %+.6f" % diff)
print("  VERDICT: %s" % verdict)
print("OUTCOME: TWIN_%s" % verdict.replace(" ", "_"))
