#!/usr/bin/env python3
"""Paired analysis of the scrambled-label control against the real-concept arm.

WHY THIS IS A SEPARATE TOOL. The verdict was pre-registered before any result existed, so it must be
computed by code that did not exist when the numbers arrived and cannot be nudged afterwards. It reads
the six run histories, pairs them BY SEED (the only comparison the two arms support), and refuses to
produce a verdict from a partial run.

Pre-registered interpretation, copied verbatim from the launcher:
  A  scrambled - real >= +1.0 points  -> matching REAL concepts is what costs.
  B  |scrambled - real| < 1.0 points  -> the cost is the extra loss term itself, whatever it matches.
  C  real - scrambled >= +1.0 points  -> label honesty itself buys accuracy.

It prints the per-seed pairs and the paired mean difference, because a mean of means can hide a seed
that moved the wrong way.
"""
import glob, json, os, statistics as st, sys

ROOT = os.environ.get("GLASSNET_ROOT") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CHAT = os.path.join(ROOT, "lens", "runs", "chat")
FINAL_EPOCH = 30

def last(pattern):
    out = {}
    for f in sorted(glob.glob(os.path.join(CHAT, pattern + "_history.jsonl"))):
        rows = [json.loads(l) for l in open(f) if l.strip()]
        if not rows:
            continue
        seed = int(os.path.basename(f).split("_s")[-1].split("_")[0])
        out[seed] = (rows[-1]["epoch"], rows[-1]["val_asst_acc"])
    return out

real = last("ours30lam06_s*")
scr  = last("ours30scr_s*")
print("REAL concept arm (lam 0.6):")
for s in sorted(real): print("   seed %d  epoch %2d  %.4f  %s" % (s, real[s][0], real[s][1], "" if real[s][0]==FINAL_EPOCH else "<- PARTIAL, excluded"))
print("SCRAMBLED label arm (same loss, meaningless targets):")
for s in sorted(scr):  print("   seed %d  epoch %2d  %.4f  %s" % (s, scr[s][0], scr[s][1], "" if scr[s][0]==FINAL_EPOCH else "<- PARTIAL, excluded"))

pairs = [(s, real[s][1], scr[s][1]) for s in sorted(set(real) & set(scr)) if real[s][0]==FINAL_EPOCH and scr[s][0]==FINAL_EPOCH]
if len(pairs) < 3:
    print("\nNO VERDICT: only %d complete seed pair(s); the pre-registered verdict needs 3." % len(pairs))
    for s, r, c in pairs:
        print("   seed %d: real %.4f  scrambled %.4f  difference %+.2f points (one pair is not a result)" % (s, r, c, (r-c)*100))
    sys.exit(0)
diffs = [(r - c) * 100 for _, r, c in pairs]
print("\npaired differences (real - scrambled), points:")
for (s, r, c), d in zip(pairs, diffs):
    print("   seed %d: %.4f vs %.4f = %+0.2f" % (s, r, c, d))
m, sd = st.mean(diffs), st.stdev(diffs)
print("\npaired mean difference %+0.2f points, SD %.2f, over %d seeds" % (m, sd, len(diffs)))
print("real mean %.4f, scrambled mean %.4f" % (st.mean([r for _,r,_ in pairs]), st.mean([c for _,_,c in pairs])))
verdict = ("C: label honesty itself buys accuracy" if m >= 1.0 else
           "A: matching real concepts is what costs" if m <= -1.0 else
           "B: the cost is the extra loss term, whatever it is asked to match")
print("VERDICT: " + verdict)
