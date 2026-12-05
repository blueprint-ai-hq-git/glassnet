ROOT = os.path.dirname(os.path.abspath(__file__))  # resolved from this file; no machine path
import os
"""Does the answer move when the state moves?

The collapse diagnosis showed the state decides the argmax (87% agreement with the state-only argmax) but only
ever produces three distinct answers across 200 contexts. This asks the follow-up directly: over pairs of real
held-out contexts, does a larger distance between states produce a larger difference between predictions?

If prediction distance stays flat as state distance grows, the state-to-answer map is compressing, and no amount
of extra state separation will help. That would make the map - not the state - the thing to rebuild.
"""
import json, sys
import numpy as np
def spearman(x, y):
    """Rank correlation without scipy: Pearson on ranks. Two-sided p by permutation is unnecessary here because
    the sample is thousands of pairs and the effect size is what matters."""
    def ranks(v):
        order = np.argsort(v)
        r = np.empty(len(v), dtype=float)
        r[order] = np.arange(len(v), dtype=float)
        return r
    rx, ry = ranks(x), ranks(y)
    rx -= rx.mean(); ry -= ry.mean()
    denom = np.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    return float((rx * ry).sum() / denom) if denom else 0.0

W = "ROOT/data/chat/prepared_mix_ctrl_honest"
words = json.load(open(W + "/vocab_v12000.json"))
UNK = words.index("<unk>")
ids = np.load(W + "/ids_v12000.npy", mmap_mode="r")


def load(path):
    z = np.load(path, allow_pickle=False)
    return {k: z[k].astype(np.float64) for k in z.files if k != "__meta__"}


def state_and_logits(p, chunk):
    H = p["Wh"].shape[0]
    xs = p["emb"][chunk[:-1]]
    h = np.zeros(H)
    for t in range(len(chunk) - 1):
        h = np.tanh(xs[t] @ p["Wx"] + h @ p["Wh"] + p["b"])
    hh = h
    if "gain_ro" in p:
        s = np.sqrt(np.mean(hh ** 2) + 1e-8)
        hh = (hh / s) * p["gain_ro"]
    lg = hh @ p["Wa"] + p["ba"] + np.maximum(xs[-1] @ p["Wd"], 0.0) @ p["emb"].T
    lg = lg.copy(); lg[UNK] = -1e9
    return h, lg


def softmax(x):
    z = np.exp(x - x.max()); return z / z.sum()


ck = sys.argv[1] if len(sys.argv) > 1 else "ROOT/lens/runs/chat/scan8_ep1500.npz"
N = int(sys.argv[2]) if len(sys.argv) > 2 else 200
p = load(ck)
rng = np.random.default_rng(0)
S, L, PR = [], [], []
for _ in range(N):
    i = int(rng.integers(0, ids.shape[0] - 40))
    h, lg = state_and_logits(p, np.asarray(ids[i:i + 33], dtype=np.int64))
    S.append(h); L.append(lg); PR.append(softmax(lg))
S = np.array(S); L = np.array(L); PR = np.array(PR)
# pairwise over a sample of pairs so the numbers stay readable
pairs = [(a, b) for a in range(N) for b in range(a + 1, N)]
rng.shuffle(pairs); pairs = pairs[:4000]
sd, ld, kd = [], [], []
for a, b in pairs:
    sd.append(float(1.0 - S[a] @ S[b] / (np.linalg.norm(S[a]) * np.linalg.norm(S[b]) + 1e-12)))
    ld.append(float(np.linalg.norm(L[a] - L[b])))
    kd.append(float(np.sum(PR[a] * np.log((PR[a] + 1e-12) / (PR[b] + 1e-12)))))
sd, ld, kd = np.array(sd), np.array(ld), np.array(kd)
rho_l = spearman(sd, ld)
rho_k = spearman(sd, np.abs(kd))
print("%s | %d contexts, %d pairs" % (ck.split("/")[-1], N, len(pairs)))
print("state distance range: %.4f .. %.4f (mean %.4f)" % (sd.min(), sd.max(), sd.mean()))
print("Spearman(state distance, logit distance) : rho %+.3f" % rho_l)
print("Spearman(state distance, |KL|)           : rho %+.3f" % rho_k)
print()
print("%-24s %14s %14s" % ("state-distance decile", "mean logit dist", "mean |KL|"))
order = np.argsort(sd)
for d in range(10):
    sel = order[d * len(order) // 10:(d + 1) * len(order) // 10]
    print("%-24s %14.4f %14.4f" % ("decile %d" % (d + 1), ld[sel].mean(), np.abs(kd[sel]).mean()))
