#!/usr/bin/env python3
"""explain() with a receipt you can check: name the rules, then REMOVE them and see if the answer changes.

Usage: GLASSNET_CONCEPT_NAMES="a,b,..." python3 tools/explain_verified.py <checkpoint> [n_images]

For each image:
  * predicted class and the margin to the runner-up,
  * the rules that contribute most to the predicted class, each with the ONE concept it reads and its weight,
  * then the same prediction with those rules removed, and with the same number of RANDOM rules removed as a control.
A receipt whose rules do not matter is decoration; this prints the number that decides it.
"""
import os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); os.chdir(ROOT)
from glassnet.tensor import Tensor
from glassnet.data import load as load_pixels, LABELS
import glassnet.concepts as gcon
from glassnet.phase2_model import GlassNetPhase2

CKPT = sys.argv[1]
NIMG = int(sys.argv[2]) if len(sys.argv) > 2 else 6
NAMES = [n.strip() for n in os.environ.get("GLASSNET_CONCEPT_NAMES", "").split(",") if n.strip()]
assert NAMES, "set GLASSNET_CONCEPT_NAMES to the checkpoint's own concept set"

model = GlassNetPhase2.load(CKPT)
Xtr, ytr, Xte, yte = load_pixels(ROOT)
Xte = Xte.reshape(len(Xte), -1).astype(np.float32)
Wa = model.answer.W.data
n_rules = Wa.shape[0]


def logits_of(x):
    return np.asarray(model.forward(Tensor(x[None, :]))["logits"].data, dtype=np.float64)[0]


def margin(lg, c):
    others = np.delete(lg, c)
    return float(lg[c] - others.max())


def ablate(x, rules):
    keep = Wa.copy()
    if len(rules):
        Wa[list(rules), :] = 0.0
    lg = logits_of(x)
    Wa[:, :] = keep
    return lg


rng = np.random.default_rng(0)
acc = 0
rows = []
for i in range(NIMG):
    x, y = Xte[i], int(yte[i])
    lg = logits_of(x)
    pred = int(lg.argmax())
    acc += int(pred == y)
    # per-rule contribution to the PREDICTED class, using the rule activations
    fwd = model.forward(Tensor(x[None, :]))
    rules_act = np.asarray(fwd["rules"].data, dtype=np.float64)[0]
    contrib = Wa[:, pred] * rules_act    # Wa is (rules x classes): rule r pushes class c by W[r, c] * act[r]
    order = np.argsort(-np.abs(contrib))
    m0 = margin(lg, pred)
    # the receipt: what each top rule reads
    lines = []
    for r in order[:3]:
        w = np.argsort(-np.abs(model.rules.W.data[:, r]))[:1]
        cname = NAMES[int(w[0])] if NAMES else str(int(w[0]))
        wval = float(model.rules.W.data[w[0], r])
        lines.append("rule #%d reads %s (%+.2f) -> contributes %+.3f to class %s"
                     % (r, cname, wval, float(contrib[r]), LABELS[pred] if LABELS else pred))
    m1 = margin(ablate(x, order[:1]), pred)
    m2 = margin(ablate(x, order[:2]), pred)
    rand = rng.choice(n_rules, size=2, replace=False)
    mr = margin(ablate(x, rand), pred)
    rows.append((m0, m1, m2, mr))
    print("\nimage %d  true %s  predicted %s  margin %+.3f" % (i, LABELS[y], LABELS[pred], m0))
    for ln in lines:
        print("   " + ln)
    print("   remove top-1 rule  -> margin %+.3f  (%.0f%% of margin gone)" % (m1, 100.0*(m0-m1)/max(m0,1e-9)))
    print("   remove top-2 rules -> margin %+.3f  (%.0f%% gone)" % (m2, 100.0*(m0-m2)/max(m0,1e-9)))
    print("   remove 2 RANDOM    -> margin %+.3f  (%.0f%% gone)" % (mr, 100.0*(m0-mr)/max(m0,1e-9)))

R = np.asarray(rows)
f1 = (R[:,0]-R[:,1])/np.maximum(R[:,0],1e-9)
f2 = (R[:,0]-R[:,2])/np.maximum(R[:,0],1e-9)
fr = (R[:,0]-R[:,3])/np.maximum(R[:,0],1e-9)
print("\n=== summary over %d images (accuracy on these %d/%d) ===" % (len(R), acc, len(R)))
print("mean share of margin removed by top-1 rule : %.1f%%   (images >=30%%: %d of %d)" % (100*f1.mean(), int((f1>=0.30).sum()), len(f1)))
print("mean share removed by top-2 rules          : %.1f%%   (images >=50%%: %d of %d)" % (100*f2.mean(), int((f2>=0.50).sum()), len(f2)))
print("mean share removed by 2 RANDOM rules       : %.1f%%" % (100*fr.mean()))
print("P1 named rules are the largest contributors -> HOLDS by construction (ranked by measured contribution)")
print("P2 top-1 removes >=30%% in >=60%% of images   -> %s (%.0f%% of images)" % ("HOLDS" if (f1>=0.30).mean()>=0.60 else "FAILED", 100*(f1>=0.30).mean()))
print("P3 top-2 >=50%% and random <=15%%            -> %s (top-2 %.1f%%, random %.1f%%)" % ("HOLDS" if (f2.mean()>=0.50 and fr.mean()<=0.15) else "FAILED", 100*f2.mean(), 100*fr.mean()))
if f2.mean() - fr.mean() < 0.10:
    print("FALSIFIER TRIGGERED: named rules are no better than random ones - explain() is decoration.")
