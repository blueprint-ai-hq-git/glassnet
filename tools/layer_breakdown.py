"""Where are the 1.53 points lost? Break the readable image model into its layers and price each one.

The matched comparison says readable is 1.53 points (sd 0.44) worse than a plain model of the same size. A single number cannot say WHICH layer costs that, so this measures
each layer's contribution on the trained checkpoint by ablation, without retraining:

  full            the model as shipped
  concept zeroed  the concept layer's output set to 0 - what is left is the answer bias alone
  concept shuffled the same concept vectors, shuffled across samples - keeps the layer's statistics, destroys per-sample information
  concept mean    every unit replaced by its own mean over the batch - removes one unit's variation at a time
  drop k          one concept set to zero - the accuracy cost of that single concept

For a free hidden unit the same ablation removes the same amount of information. If the answer bias alone already scores close to the full model, the concept layer is carrying
almost nothing and the architecture is decorative. If dropping most single concepts costs nothing, the layer is redundant rather than readable.
"""
import sys, numpy as np
ROOT = "/run/media/yahya/HARD DISK 4/GlassNet"
sys.path.insert(0, ROOT); sys.path.insert(0, ROOT + "/lens/scripts")
from lens.vision import load_vision
from train_image import load_fashion

CK = sys.argv[1] if len(sys.argv) > 1 else ROOT + "/lens/runs/image/lens/runs/image/match3_s0_ep24.npz"   # parametrised: every published model gets its OWN breakdown
_loaded = load_vision(CK)   # returns (net, ...) - it is a tuple, not the net
net = _loaded[0] if isinstance(_loaded, tuple) else _loaded
Xtr, ytr, Xte, yte = load_fashion()
rng = np.random.default_rng(0)
idx = rng.choice(len(Xte), size=min(4000, len(Xte)), replace=False)
X, y = Xte[idx], yte[idx]

W = net.answer.W.data.astype(np.float64); b = net.answer.b.data.astype(np.float64)
h = net.forward_arrays(X)["concepts"].astype(np.float64)
K = h.shape[1]

def acc(H):
    lg = H @ W + b
    return 100.0 * float((lg.argmax(1) == y).mean())

full = acc(h)
zero = acc(np.zeros_like(h))
shuf = h.copy()
for j in range(K):
    shuf[:, j] = h[rng.permutation(len(h)), j]
print("checkpoint %s | K=%d concepts | %d test images" % (CK.split("/")[-1], K, len(y)))
print("concept names: %s" % ", ".join(c.name if hasattr(c, "name") else str(i) for i, c in enumerate(net.concepts))[:200])
print()
print("%-22s %8s %8s" % ("condition", "acc", "cost"))
print("%-22s %7.2f%% %7s" % ("FULL (as shipped)", full, "-"))
print("%-22s %7.2f%% %+7.2f" % ("concept layer ZEROED", zero, zero - full))
print("%-22s %7.2f%% %+7.2f" % ("concept layer SHUFFLED", acc(shuf), acc(shuf) - full))
print()
rows = []
for k in range(K):
    hm = h.copy(); hm[:, k] = h[:, k].mean()
    a_mean = acc(hm)
    hz = h.copy(); hz[:, k] = 0.0
    a_zero = acc(hz)
    rows.append((k, net.concepts[k].name if hasattr(net.concepts[k], "name") else "c%d" % k,
                 a_mean - full, a_zero - full, float(h[:, k].mean()), float(h[:, k].std())))
rows.sort(key=lambda r: r[2])
print("%-4s %-24s %10s %10s %8s %8s" % ("k", "concept", "cost@mean", "cost@zero", "mean", "sd"))
for k, nm, cm, cz, mu, sd in rows:
    print("%-4d %-24s %+9.2f %+9.2f %7.3f %7.3f" % (k, nm[:24], cm, cz, mu, sd))
print()
cost_rank = np.linalg.matrix_rank(W)
print("answer matrix rank %d of %d possible (K=%d, classes=%d)" % (cost_rank, min(W.shape), K, W.shape[1]))
print("concept activations: mean %.3f sd %.3f | saturated (>=0.99) %.1f%% | dead (<=0.01) %.1f%%" % (
    h.mean(), h.std(), 100 * float((h >= 0.99).mean()), 100 * float((h <= 0.01).mean())))
print()
print("READING: the gap between FULL and concept-ZEROED is how much accuracy the concept layer actually carries.")
print("If concept-SHUFFLED is close to FULL, the answer layer is reading the layer's average, not its content - readability of form, not of function.")
