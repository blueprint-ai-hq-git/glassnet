import os
"""Does the saturation GROW with training, or is it there from the start?

Measured fact: scan9_ep1500 predicts one token with 0.007 nats of entropy and is wrong 83% of the time. Two very different stories produce that:
  A  the readout's effective scale grows during training, driving logits apart until the softmax is one-hot. Fix is about scale/normalisation.
  B  the logits are huge from the first checkpoint, i.e. the readout was born saturated and training never had a gradient reason to soften it. Fix is about initialisation/objective.

Measure logit spread, entropy and accuracy at every checkpoint on the same held-out tokens.
"""
import sys, json, numpy as np
P = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
W = P + "/data/chat/prepared_mix_ctrl_honest"
ids = np.load(W + "/ids_v12000.npy", mmap_mode="r")
CH, N, start = 128, 12, None
start = int(len(ids) * 0.97)

def run(p, seq):
    H = p["Wh"].shape[0]
    h = np.zeros(H); hs = []
    for i in seq:
        h = np.tanh(p["emb"][i] @ p["Wx"] + h @ p["Wh"] + p["b"]); hs.append(h.copy())
    hs = np.array(hs)
    s = np.sqrt(np.mean(hs ** 2, axis=-1, keepdims=True) + 1e-8)
    return ((hs / s) * p["gain_ro"]) @ p["Wa"] + p["ba"]

lnV = None
print("%-8s %9s %9s %9s %10s %9s" % ("ckpt", "logit_rng", "max|lg|", "entropy", "%unif", "acc%"))
rows = []
for ep in (250, 500, 750, 1000, 1250, 1500):
    z = np.load(P + "/lens/runs/chat/scan9_ep%d.npz" % ep, allow_pickle=False)
    p = {k: z[k].astype(np.float64) for k in z.files if k != "__meta__"}
    V = p["Wa"].shape[1]; lnV = float(np.log(V))
    E = 0.0; A = 0; tot = 0; rng = 0.0; mx = 0.0
    for c in range(N):
        s = start + c * CH
        x = np.asarray(ids[s:s + CH], dtype=np.int64); y = np.asarray(ids[s + 1:s + CH + 1], dtype=np.int64)
        lg = run(p, x)
        m = lg.max(axis=-1, keepdims=True); z2 = lg - m
        lse = m + np.log(np.exp(z2).sum(axis=-1, keepdims=True)); lp = z2 - lse
        E += float(-(np.exp(lp) * lp).sum(axis=-1).mean()) * len(y)
        A += int((lg.argmax(1) == y).sum()); tot += len(y)
        rng += float((lg.max(axis=1) - lg.min(axis=1)).mean()) * len(y); mx = max(mx, float(np.abs(lg).max()))
    E /= tot; rng /= tot
    print("%-8s %9.1f %9.1f %9.4f %9.2f%% %9.2f" % ("ep%d" % ep, rng, mx, E, 100 * E / lnV, 100 * A / tot))
    rows.append((ep, rng, E, 100 * A / tot))
print()
first, last = rows[0], rows[-1]
print("VERDICT: logit range %.1f -> %.1f (%.2fx), entropy %.4f -> %.4f, accuracy %.2f%% -> %.2f%%" % (
    first[1], last[1], last[1] / max(first[1], 1e-9), first[2], last[2], first[3], last[3]))
print("  %s" % ("A - the spread GROWS with training" if last[1] > 1.5 * first[1] else "B - the spread is already large at ep250: saturation is present from the start"))
