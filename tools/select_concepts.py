#!/usr/bin/env python3
"""tools/select_concepts.py - choose a concept set that is BOTH learnable and mutually distinguishable.

Two criteria, both measured on the TRAIN split only (the test split is not looked at):
 1. learnability: a ridge probe from the 784 pixels to the feature, scored by rank agreement (Spearman) on a held-out slice
    of train. A concept a linear read of the pixels cannot recover is a concept no concept neuron can honestly claim.
 2. diversity: greedy selection, refusing any candidate that correlates |spearman| >= LIM with an already-selected feature,
    because two names a human cannot tell apart cannot be audited separately (the original set has pairs at 0.926).

Writes data/concepts_selected.npz (same Ctr/Cte/lo/hi layout as the original cache) plus data/concepts_selected.json so every
later report can print the chosen names and what each name means.
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from glassnet import data as gd
from glassnet import concept_pool as cp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
K = int(sys.argv[1]) if len(sys.argv) > 1 else 14
LIM = float(sys.argv[2]) if len(sys.argv) > 2 else 0.60
# MIN_STD filters on DISPERSION. Measured 2026-11-12: concept causal influence tracks activation variance, not the rule weight
# a concept attracts - concepts with influence <1.5% had mean activation std 0.101 against 0.160 for concepts above 10%. A
# candidate that barely moves across images cannot change an answer, so it is excluded before training rather than pruned after.
MIN_STD = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0

Xtr, ytr, Xte, yte = gd.load(os.path.join(ROOT, "data"))
raw_tr, names = cp.compute_pool(Xtr)
raw_te, _ = cp.compute_pool(Xte)
print("candidate pool: %d features" % len(names))

def rank(v):
    return np.argsort(np.argsort(v)).astype(np.float64)

def spearman(a, b):
    ra, rb = rank(a) - rank(a).mean(), rank(b) - rank(b).mean()
    d = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / d) if d > 0 else 0.0

# ---- criterion 1: learnability by a ridge probe (train fit on 20k, scored on the next 10k) ----
n_fit, n_val = 20000, 10000
P_fit, P_val = Xtr[:n_fit], Xtr[n_fit:n_fit + n_val]
mu, sd = P_fit.mean(axis=0), P_fit.std(axis=0) + 1e-8
Z_fit, Z_val = (P_fit - mu) / sd, (P_val - mu) / sd
A = Z_fit.T @ Z_fit + 1.0 * np.eye(Z_fit.shape[1])
probe = np.zeros(len(names))
for k in range(len(names)):
    y = raw_tr[:n_fit, k].astype(np.float64)
    yc = y - y.mean()
    w = np.linalg.solve(A, Z_fit.T @ yc)
    pred = Z_val @ w
    probe[k] = spearman(pred, raw_tr[n_fit:n_fit + n_val, k])
print("\n%-19s %-8s %s" % ("candidate", "probe", "meaning"))
for k in np.argsort(-probe):
    print("%-19s %+.3f   %s" % (names[k], probe[k], cp.DESC[names[k]]))

# ---- criterion 2: greedy diverse selection ----
# dispersion of each candidate on its normalised [0,1] scale, for the filter and the report
_norm_tr, _lo, _hi = cp.normalise(raw_tr)
disp = _norm_tr.std(axis=0)
print("\n%-19s %-8s %-8s %s" % ("candidate", "probe", "std", "passes filter?"))
for k in np.argsort(-probe):
    print("%-19s %+.3f   %.3f    %s" % (names[k], probe[k], disp[k], "yes" if (probe[k] >= 0.30 and disp[k] >= MIN_STD) else "NO"))

sel = []
for k in np.argsort(-probe):
    if probe[k] < 0.30:
        continue
    if disp[k] < MIN_STD:
        continue
    if all(abs(spearman(raw_tr[:, k], raw_tr[:, j])) < LIM for j in sel):
        sel.append(k)
    if len(sel) == K:
        break
if len(sel) < K:
    print("\nWARNING: only %d candidates satisfy |spearman| < %.2f with their predecessors; keeping that many." % (len(sel), LIM))
chosen = [names[k] for k in sel]
print("\nSELECTED %d concepts (greedy by probe, mutual |spearman| < %.2f):" % (len(sel), LIM))
for k in sel:
    print("   %-19s probe %+.3f" % (names[k], probe[k]))
S = np.array(sel)
Ctr, lo, hi = cp.normalise(raw_tr[:, S])
Cte, _, _ = cp.normalise(raw_te[:, S], lo, hi)
np.savez(os.path.join(ROOT, "data", "concepts_selected.npz"), Ctr=Ctr, Cte=Cte, lo=lo, hi=hi)
json.dump({"names": chosen, "probe": [float(probe[k]) for k in sel], "std": [float(disp[k]) for k in sel],
           "desc": {n: cp.DESC[n] for n in chosen}, "diversity_limit": LIM, "min_std": MIN_STD},
          open(os.path.join(ROOT, "data", "concepts_selected.json"), "w"), indent=1)
print("\n[wrote] data/concepts_selected.npz  Ctr %s  Cte %s" % (Ctr.shape, Cte.shape))
print("[wrote] data/concepts_selected.json")
