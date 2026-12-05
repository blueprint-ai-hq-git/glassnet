ROOT = os.path.dirname(os.path.abspath(__file__))  # resolved from this file; no machine path
import os
"""Is the cell's state doing anything? Measure ||c_t|| and cosine(c_t, c_t+1) DURING training.

The pre-registered measurement from docs/history/COMPOSITION-CERTIFIED.md. The harness sat at exactly uniform, which is what happens when the readout's input is near zero or near
constant. Composition is certified, so the gradients are not the fault. This separates the two remaining possibilities:

  A  ||c_t|| collapses toward 0, or consecutive states barely turn (cosine ~1)  -> nothing to read; fix the cell's input/forget scale
  B  ||c_t|| is healthy and consecutive states turn normally, yet the loss is uniform -> the fault is the readout or the data path, a different fix
"""
import sys, json, numpy as np
sys.path.insert(0, ROOT)
from lens import cell as C

P = ROOT
W = P + "/data/chat/prepared_mix_ctrl_honest"
words = json.load(open(W + "/vocab_v12000.json")); UNK = words.index("<unk>")
emb = np.load(P + "/lens/runs/chat/scan9_ep1500.npz", allow_pickle=False)["emb"].astype(np.float64)
ids = np.load(W + "/ids_v12000.npy", mmap_mode="r")
V, d = emb.shape; H = 64; T = 64
rng = np.random.default_rng(0)
p = C.init(d, H, seed=0)
Wc = rng.standard_normal((H, V)) * 0.2
bc = np.zeros(V)

def probe(tag, chunks):
    toks = chunks[0]
    xs = emb[toks[:-1]]
    cs, _ = C.forward(p, xs, H)
    norms = np.linalg.norm(cs, axis=1)
    cos = [float(cs[t] @ cs[t+1] / (np.linalg.norm(cs[t]) * np.linalg.norm(cs[t+1]) + 1e-12)) for t in range(len(cs) - 1)]
    lg = cs @ Wc + bc
    print("   %-10s ||c|| mean %.4f (t=1 %.4f, t=%d %.4f) | cosine(c_t,c_t+1) %.4f | logit sd %.4f" % (
        tag, norms.mean(), norms[0], len(norms), norms[-1], float(np.mean(cos)), float(lg.std())), flush=True)

def step(chunks, lr):
    global Wc, bc
    B = chunks.shape[0]
    gP = {k: np.zeros_like(v) for k, v in p.items()}
    gWc = np.zeros_like(Wc); gbc = np.zeros_like(bc)
    tot = 0.0
    for b in range(B):
        toks = chunks[b]
        xs = emb[toks[:-1]]
        cs, cache = C.forward(p, xs, H)
        lg = cs @ Wc + bc
        lg = lg.copy(); lg[:, UNK] = -1e9
        y = toks[1:]
        m = lg.max(axis=1, keepdims=True); e = np.exp(lg - m); pr = e / e.sum(axis=1, keepdims=True)
        w = (y != UNK).astype(np.float64); w = w / max(w.sum(), 1.0)
        tot += float(-(w * np.log(pr[np.arange(len(y)), y] + 1e-12)).sum())
        dl = pr.copy(); dl[np.arange(len(y)), y] -= 1.0; dl *= w[:, None]
        gWc += cs.T @ dl; gbc += dl.sum(0)
        g = C.backward(p, cache, dl @ Wc.T)
        for k in gP: gP[k] += g[k]
    for k in p: p[k] -= lr * gP[k] / B
    Wc -= lr * gWc / B; bc -= lr * gbc / B
    return tot / B

chunks = np.stack([np.asarray(ids[int(rng.integers(0, 200000)):][:T + 1], dtype=np.int64) for _ in range(4)])
print("state probe, H=%d d=%d V=%d T=%d" % (H, d, V, T))
probe("step 0", chunks)
for st in range(1, 61):
    ch = np.stack([np.asarray(ids[int(rng.integers(0, 200000)):][:T + 1], dtype=np.int64) for _ in range(4)])
    loss = step(ch, 1e-2)
    if st in (20, 40, 60):
        probe("step %d (loss %.4f)" % (st, loss), chunks)
