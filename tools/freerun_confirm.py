import os
"""Firm up the free-running difference between radius 0.9 and 1.0 before any claim.

The 8-start probe gave 4.38% -> 9.06%, which is 4.68 points on 320 tokens - suggestive at roughly 2.3 sigma, not decisive. This runs 40 starts x 40 steps = 1,600 tokens per
radius, matched pairs (same start, same truth), and reports the paired difference with a bootstrap interval, which is the statistic this project requires for small effects.
"""
import json, numpy as np
P = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
W = P + "/data/chat/prepared_mix_ctrl_honest"
words = json.load(open(W + "/vocab_v12000.json")); UNK = words.index("<unk>")
p0 = {k: v.astype(np.float64) for k, v in np.load(P + "/lens/runs/chat/scan9_ep1500.npz", allow_pickle=False).items() if k != "__meta__"}
ids = np.load(W + "/ids_v12000.npy", mmap_mode="r")
H = p0["Wh"].shape[0]
CTX, STEP, NST = 64, 40, 40
base = int(len(ids) * 0.97)

def with_radius(r):
    q = {k: v.copy() for k, v in p0.items()}
    rad = float(np.max(np.abs(np.linalg.eigvals(q["Wh"]))))
    q["Wh"] = q["Wh"] * (r / rad)
    return q

def per_start(p):
    out = []
    for k in range(NST):
        s0 = base + k * 200 + (128 - CTX)
        ctx = np.asarray(ids[s0:s0 + CTX], dtype=np.int64)
        truth = np.asarray(ids[s0 + CTX:s0 + CTX + STEP], dtype=np.int64)
        h = np.zeros(H)
        for i in ctx: h = np.tanh(p["emb"][i] @ p["Wx"] + h @ p["Wh"] + p["b"])
        last = int(ctx[-1]); ok = 0; outs = []
        for t in range(STEP):
            s = np.sqrt(np.mean(h ** 2) + 1e-8)
            lg = ((h / s) * p["gain_ro"]) @ p["Wa"] + p["ba"]
            if "Wd" in p: lg = lg + np.maximum(p["emb"][last] @ p["Wd"], 0.0) @ p["emb"].T
            lg = lg.copy(); lg[UNK] = -1e9
            pr = int(lg.argmax()); outs.append(pr)
            ok += int(pr == truth[t])
            last = pr; h = np.tanh(p["emb"][pr] @ p["Wx"] + h @ p["Wh"] + p["b"])
        out.append((ok, len(truth), 1.0 - len(set(outs)) / STEP))
    return out

A = per_start(with_radius(0.9)); B = per_start(with_radius(1.0))
a_ok = sum(x[0] for x in A); b_ok = sum(x[0] for x in B); tot = sum(x[1] for x in A)
print("radius 0.9: free-running %d/%d = %.2f%%  repetition %.3f" % (a_ok, tot, 100 * a_ok / tot, np.mean([x[2] for x in A])))
print("radius 1.0: free-running %d/%d = %.2f%%  repetition %.3f" % (b_ok, tot, 100 * b_ok / tot, np.mean([x[2] for x in B])))
d = np.array([b[0] - a[0] for a, b in zip(A, B)], dtype=float)
rng = np.random.default_rng(0)
bs = np.array([d[rng.integers(0, len(d), len(d))].sum() / tot * 100 for _ in range(4000)])
lo, hi = np.percentile(bs, [2.5, 97.5])
print("paired difference per start: mean %.3f tokens of %d  | bootstrap 95%% CI on the rate: [%+.2f, %+.2f] points" % (d.mean(), STEP, lo, hi))
print("VERDICT: %s" % ("RESOLVABLE - the radii differ on free-running accuracy" if (lo > 0 or hi < 0) else "NOT RESOLVABLE at this sample"))
