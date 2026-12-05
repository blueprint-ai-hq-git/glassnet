"""Is a concept neuron a bad detector, or a good detector with a misplaced threshold?

The audit's legacy gate is threshold-free (AUROC) plus a firing floor at a FIXED 0.5 cut. Measured on the
boosted readable model: median precision 0.068, median recall 0.113, and 0 of 36 concepts reach
precision >= 0.5 AND recall >= 0.5 at that cut - while AUROC stays 0.58-0.68. Those two facts together do
not mean the detectors are absent; they mean the 0.5 cut is in the wrong place for most concepts.

This sweeps the cut per concept and reports:
  n1                  windows where the claim is actually true (the noise floor: with few positives,
                      a single threshold's precision is a coin flip)
  F1 @ 0.5            what the shipped threshold achieves
  best F1 + its cut   what the same neuron could achieve with a calibrated cut
  AUROC               threshold-free ranking, for reference

If best F1 is far above F1 @ 0.5, the defect is calibration of the readout, not the concept.
"""
import sys, os, json, numpy as np
P = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for d in (P, P + "/lens", P + "/lens/scripts"):
    sys.path.insert(0, d)
from lens import api as L
import chat_data

CK = sys.argv[1] if len(sys.argv) > 1 else P + "/lens/runs/chat/boostrare_d512_s0_best.npz"
N = int(os.environ.get("GN_AUDIT_N", "800"))

m = L.load(CK, device="cpu")
d = chat_data.build()
ids, vocab, bounds = d["ids"], d["vocab"], d["bounds"]
split = np.load(P + "/data/chat/prepared_mix_ctrl_honest/split_matched_v1.npy")
X, _, _ = chat_data.make_windows(ids, bounds, split, m.W, which=1, return_index=True, max_windows=N, seed=7)
X = np.asarray(X, dtype=np.int64)
h = m.forward_arrays(X)["concepts"]

rows = []
for i, c in enumerate(m.concepts):
    tgt = np.asarray(c.labels(X)).astype(bool)
    n1 = int(tgt.sum()); n0 = int((~tgt).sum())
    if n1 == 0 or n0 == 0:
        continue
    score = h[:, i]

    def f1_at(thr):
        fired = score > thr
        nf = int(fired.sum())
        if nf == 0:
            return 0.0, 0.0, 0.0
        tp = int((fired & tgt).sum())
        prec = tp / nf
        rec = tp / n1
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        return f1, prec, rec

    f1_fixed, p_fixed, r_fixed = f1_at(0.5)
    best = (-1.0, 0.5, 0.0, 0.0)
    for thr in np.unique(np.round(score, 6)):
        f1, pr, rc = f1_at(thr)
        if f1 > best[0]:
            best = (f1, float(thr), pr, rc)
    rows.append((c.name, n1, f1_fixed, p_fixed, r_fixed, best[0], best[1], best[2], best[3]))

print("checkpoint %s | %d windows | window length %d" % (CK.split("/")[-1], len(X), m.W))
print("%-24s %5s %7s %7s %7s | %8s %8s %7s %7s" %
      ("concept", "n1", "F1@.5", "prec", "rec", "best F1", "at cut", "prec", "rec"))
for r in sorted(rows, key=lambda z: -z[5]):
    print("%-24s %5d %7.3f %7.3f %7.3f | %8.3f %8.3f %7.3f %7.3f" % r)

n = len(rows)
fx = np.array([r[2] for r in rows]); bs = np.array([r[5] for r in rows])
pn = np.array([r[7] for r in rows]); rc = np.array([r[8] for r in rows])
print()
print("median F1 at the shipped 0.5 cut : %.3f" % np.median(fx))
print("median best achievable F1        : %.3f" % np.median(bs))
print("concepts reaching prec>=0.5 and rec>=0.5 at the 0.5 cut : %d of %d" % (int(((np.array([r[3] for r in rows]) >= 0.5) & (np.array([r[4] for r in rows]) >= 0.5)).sum()), n))
print("concepts reaching prec>=0.5 and rec>=0.5 at their BEST cut: %d of %d" % (int(((pn >= 0.5) & (rc >= 0.5)).sum()), n))
print("median positives per concept (n1): %d of %d windows" % (int(np.median([r[1] for r in rows])), len(X)))
