import os
"""Two numbers from the temperature sweep cannot both be true: entropy 0.0079 nats (one-hot) coexists with mean top-1 probability 0.00%.
Find which computation is wrong before either is quoted."""
import numpy as np
P = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
W = P + "/data/chat/prepared_mix_ctrl_honest"
ids = np.load(W + "/ids_v12000.npy", mmap_mode="r")
z = np.load(P + "/lens/runs/chat/scan9_ep1500.npz", allow_pickle=False)
p = {k: z[k].astype(np.float64) for k in z.files if k != "__meta__"}
H = p["Wh"].shape[0]; V = p["Wa"].shape[1]
print("V=%d H=%d | gain_ro range %.3f..%.3f | Wa abs mean %.4f max %.3f" % (
    V, H, p["gain_ro"].min(), p["gain_ro"].max(), np.abs(p["Wa"]).mean(), np.abs(p["Wa"]).max()))
s = int(len(ids) * 0.97)
x = np.asarray(ids[s:s + 128], dtype=np.int64)
h = np.zeros(H); hs = []
for i in x:
    h = np.tanh(p["emb"][i] @ p["Wx"] + h @ p["Wh"] + p["b"]); hs.append(h.copy())
hs = np.array(hs)
scl = np.sqrt(np.mean(hs ** 2, axis=-1, keepdims=True) + 1e-8)
lg = ((hs / scl) * p["gain_ro"]) @ p["Wa"] + p["ba"]
print("logits: min %.3f max %.3f mean %.3f | row range mean %.2f" % (lg.min(), lg.max(), lg.mean(), (lg.max(1)-lg.min(1)).mean()))
for T in (1.0, 4.0):
    l = lg / T
    m = l.max(axis=1, keepdims=True)
    z2 = l - m
    ex = np.exp(z2)
    pr = ex / ex.sum(axis=1, keepdims=True)
    ent = -(pr * np.log(pr + 1e-300)).sum(axis=1)
    print("T=%.1f: top1 prob mean %.6f (min %.6f max %.6f) | entropy mean %.6f | sum(pr) %.12f" % (
        T, pr.max(1).mean(), pr.max(1).min(), pr.max(1).max(), ent.mean(), pr.sum(1).mean()))
    # the expression used in the sweep, computed the same way, for comparison
    lse = m + np.log(ex.sum(axis=1, keepdims=True)); lp = z2 - lse
    print("        sweep-style: entropy %.6f  top1 %.6f" % (
        float(-(np.exp(lp) * lp).sum(axis=1).mean()), float(np.exp(lp.max(axis=1)).mean())))
