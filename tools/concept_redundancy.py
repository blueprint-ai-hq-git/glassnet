"""Why can't a person name the concept neurons, if the gate says 35/36 track their labels?

LOOK INSIDE (standing rule, 2026-11-10). Outside view: the AUROC coverage gate passes 35/36, so each neuron
tracks the concept it was trained on. Inside view: `docs/SYMBOL-FORENSICS.md` showed their answer-layer rows
pointing at unrelated word scatter (c0: 'might pound german bills flood luck'), which is not a meaning.

PREDICTION, recorded before measuring: the 36 answer-layer rows will be strongly correlated with each other, so the
answer layer reads a handful of shared directions rather than 36 separable features. If that holds, a neuron can
track its own label (AUROC high) while no single neuron means anything downstream - which is exactly the
contradiction on the board.

Measured: row norms, mean pairwise |cosine| between rows, the promotion ratio (effective number of directions from
the participation ratio of the singular values), and how much of the logit spread each concept explains on real
validation windows.
"""
import json, sys
import numpy as np
sys.path.insert(0, "/run/media/yahya/HARD DISK 4/GlassNet")
from lens import api as L

W = "/run/media/yahya/HARD DISK 4/GlassNet/data/chat/prepared_mix_ctrl_honest"
ck = sys.argv[1] if len(sys.argv) > 1 else "/run/media/yahya/HARD DISK 4/GlassNet/lens/runs/chat/matched_d512_s0_best.npz"
m = L.load(ck, device="cpu")
AW = np.asarray(m.answer.W.data, dtype=np.float64)          # (K, V)
K = AW.shape[0]
print("PREDICTION (before measuring): concept rows are strongly correlated, effective count far below %d." % K)
print("checkpoint %s | answer.W %s" % (ck.split("/")[-1], AW.shape))

norms = np.linalg.norm(AW, axis=1)
unit = AW / (norms[:, None] + 1e-12)
cos = unit @ unit.T
off = cos[~np.eye(K, dtype=bool)]
print("\nrow norms: min %.3f  median %.3f  max %.3f" % (norms.min(), np.median(norms), norms.max()))
print("pairwise cosine between concept rows: mean %+.3f  mean|.| %.3f  max %+.3f" %
      (off.mean(), np.abs(off).mean(), off.max()))

sv = np.linalg.svd(AW, compute_uv=False)
pr = (sv.sum() ** 2) / (sv ** 2).sum()
cum = np.cumsum(sv ** 2) / (sv ** 2).sum()
print("\nsingular values: top-1 holds %.1f%% of the energy, top-5 hold %.1f%%" % (100 * cum[0], 100 * cum[4]))
print("participation ratio (effective number of independent directions): %.2f of %d" % (pr, K))
print("VERDICT:", "CORRELATED / redundant (prediction holds)" if (np.abs(off).mean() > 0.4 or pr < K / 2)
      else "independent enough that redundancy does NOT explain it")

# how much of the real logit spread each concept explains on validation windows
d = np.load("/run/media/yahya/HARD DISK 4/GlassNet/data/chat/prepared_mix_ctrl_honest/bounds_v12000.npy")
ids = np.load(W + "/ids_v12000.npy", mmap_mode="r")
split = np.load(W + "/split_matched_v1.npy")
val = [int(c) for c in np.where(split == 1)[0][:400]]
rng = np.random.default_rng(0)
H = []
for c in val:
    a, b = int(d[c]), int(d[c + 1])
    if b - a < m.W + 3:
        continue
    s = int(rng.integers(a, b - m.W - 1))
    out = m.forward(np.asarray(ids[s:s + m.W], dtype=np.int64)[None, :])
    H.append(np.asarray(out["concepts"].data, dtype=np.float64).reshape(-1))
H = np.asarray(H)
contrib = (H.T ** 2) @ np.ones(len(H))[:, None] * (norms ** 2)[:, None]
tot = contrib.sum() + 1e-12
share = (contrib.ravel() / tot)
order = np.argsort(-share)
print("\nlogit energy explained per concept on %d validation windows:" % len(H))
print("  top 3 concepts explain %.1f%% (c%d %.1f%%, c%d %.1f%%, c%d %.1f%%)"
      % (100 * share[order[:3]].sum(), order[0], 100 * share[order[0]],
         order[1], 100 * share[order[1]], order[2], 100 * share[order[2]]))
print("  bottom 10 concepts together explain %.2f%%" % (100 * share[order[-10:]].sum()))
print("  concept activation spread: mean %.3f sd %.3f (saturated near 1 = not discriminating)"
      % (H.mean(), H.std()))


# SECOND MEASUREMENT: is the readable path even load-bearing?
# Redundancy was falsified, so the next candidate is relevance: if the copy path carries most of the logit
# variation, a person cannot read the model's behaviour off the concepts no matter how well each tracks its label.
E = np.asarray(m.emb.data, dtype=np.float64)
DM = np.asarray(m.dmix.data, dtype=np.float64)
AB = np.asarray(m.answer.b.data, dtype=np.float64).reshape(-1)
AWm = np.asarray(m.answer.W.data, dtype=np.float64)
ce = de = 0.0
agree = 0
n = 0
for c in val[:250]:
    a, b = int(d[c]), int(d[c + 1])
    if b - a < m.W + 3:
        continue
    s0 = int(rng.integers(a, b - m.W - 1))
    out = m.forward(np.asarray(ids[s0:s0 + m.W], dtype=np.int64)[None, :])
    h = np.asarray(out["concepts"].data, dtype=np.float64).reshape(-1)
    xf = np.asarray(out["window_input"].data, dtype=np.float64).reshape(1, -1)
    lc = h @ AWm + AB
    ld = np.maximum(xf @ DM, 0.0) @ E.T
    ce += float(lc.var()); de += float(ld.ravel().var())
    agree += int(np.argmax(lc) == np.argmax(lc + ld.ravel()))
    n += 1
print("\nreadable (concept) path vs copy path, %d validation windows:" % n)
print("  logit variance from the concept path: %.1f" % (ce / n))
print("  logit variance from the copy path   : %.1f" % (de / n))
print("  concept path alone picks the same token as the full model: %.1f%% of the time" % (100 * agree / n))
print("  VERDICT:", "the readable path is nearly decorative" if (ce / max(de, 1e-9) < 0.25 or agree / n < 0.5)
      else "the readable path carries the decision")
