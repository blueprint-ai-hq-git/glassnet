#!/usr/bin/env python3
"""k2048_verdict.py - binary verdict: does a k=2048 GlassLayer retrain close the 0.54 CE gap?

glass k=1024 : lens/runs/roll-CLEAN-100M/speak_meta.json  best_val 4.12109
twin PlainFFN: lens/runs/roll-TWIN-100M/speak_meta.json   best_val 3.58075
k=2048 glass : lens/runs/roll-K2048-100M/speak_meta.json  (this run)

Pre-written gate (lens/runs/K2048-PREDICTIONS.txt):
  CAP FIXED  best_val <= 3.63075
  PARTIAL    3.63075 < best_val <= 4.07109
  NO CHANGE  4.07109 < best_val <= 4.17109
  WORSE      best_val > 4.17109
"""
import json

G = json.load(open("lens/runs/roll-CLEAN-100M/speak_meta.json"))
T = json.load(open("lens/runs/roll-TWIN-100M/speak_meta.json"))
K = json.load(open("lens/runs/roll-K2048-100M/speak_meta.json"))
g, t, k = float(G["best_val"]), float(T["best_val"]), float(K["best_val"])
gap = g - t
rec = (g - k) / gap if gap > 0 else float("nan")
if k <= 3.63075:
    v = "CAP FIXED"
elif k <= 4.07109:
    v = "PARTIAL"
elif k <= 4.17109:
    v = "NO CHANGE"
else:
    v = "WORSE"
out = {"glass_k1024": g, "twin_plain": t, "k2048": k,
       "gap_glass_minus_twin": round(gap, 6), "recovered_fraction": round(rec, 4),
       "verdict": v}
json.dump(out, open("lens/runs/K2048-VERDICT.json", "w"), indent=1)
print("k=2048 GlassLayer retrain vs the 0.54 CE gap (dense_day_sft, 12000 steps, lr 1e-4)")
print("  glass k=1024 : %.5f" % g)
print("  twin  PlainFFN: %.5f   (gap %.5f)" % (t, gap))
print("  k=2048 glass : %.5f   recovered %.1f%% of the gap" % (k, 100.0 * rec))
print("  VERDICT: %s" % v)
print("OUTCOME: K2048_%s" % v.replace(" ", "_"))
