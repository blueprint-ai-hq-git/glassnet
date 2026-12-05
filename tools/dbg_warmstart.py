ROOT = os.path.dirname(os.path.abspath(__file__))  # resolved from this file; no machine path
import os
"""Why did the warm-start pilot diverge? Measure, do not guess.

Three questions, in order:
  1. at lr=0, is the loss the shipped model's loss? (does the transfer actually work)
  2. what is the SIZE of the gradient for each parameter group? (is one group 1000x the others)
  3. does a very small lr decrease the loss at all? (is the direction right, or is the backward wrong)
"""
import sys, numpy as np
sys.path.insert(0, ROOT)
from lens import block as B
P = ROOT
D = P + "/data/chat/prepared_mix_ctrl_honest"
CK = P + "/lens/runs/chat/warmstart_block1_d1024.npz"
import json
z = np.load(CK, allow_pickle=True); meta = json.loads(str(z["__meta__"]))
Pm = {k: z[k].astype(np.float32) for k in z.files if k != "__meta__"}
blk = {k.replace("block.", ""): Pm[k] for k in list(Pm) if k.startswith("block.")}
blk["_d"], blk["_h"], blk["_g"] = meta["d"], meta["heads"], meta["kv_heads"]
blk["_dh"], blk["_ff"] = meta["d"] // meta["heads"], meta["ff"]
blk["alpha"] = np.float32(1.0)
emb, cW, cb, aW, ab = Pm["emb"], Pm["concept.W"], Pm["concept.b"], Pm["answer.W"], Pm["answer.b"]
V, Dm = emb.shape; W = meta["window"]
ids = np.load(D + "/ids_v12000.npy", mmap_mode="r")
bounds = np.load(D + "/bounds_v12000.npy", mmap_mode="r")
split = np.load(D + "/split_matched_v1.npy", mmap_mode="r")
starts = []
for j in range(len(bounds) - 1):
    if int(split[j]) != 0: continue
    b0, b1 = int(bounds[j]), int(bounds[j+1])
    for s in range(b0, b1 - W - 1, W):
        starts.append(s)
        if len(starts) >= 64: break
    if len(starts) >= 64: break
starts = np.array(starts)

PARAMS = ["emb", "concept.W", "concept.b", "answer.W", "answer.b"] + ["block." + k for k in ("n1","Wq","Wk","Wv","Wo","n2","Wg","Wu","Wd")]

def fwd(start, blocked=False):
    win = np.asarray(ids[start:start+W], dtype=np.int64); tgt = int(ids[start+W])
    x = emb[win]
    if blocked:
        y, cache = B.forward(blk, x, np.arange(W, dtype=np.float32))
    else:
        y, cache = x, None
    flat = y.reshape(W*Dm)
    h = 1.0/(1.0+np.exp(-(flat @ cW + cb)))
    logits = h @ aW + ab
    m = logits.max(); lse = m + np.log(np.exp(logits-m).sum())
    return lse - logits[tgt], (win, cache, flat, h, logits, lse, tgt, blocked)

def bwd(cp):
    win, cache, flat, h, logits, lse, tgt, blocked = cp
    gl = np.exp(logits - lse); gl[tgt] -= 1.0
    g = {"answer.W": np.outer(h, gl), "answer.b": gl.copy()}
    dh = aW @ gl
    dz = dh * h * (1.0-h)
    g["concept.W"] = np.outer(flat, dz); g["concept.b"] = dz.copy()
    if blocked:
        dflat = (cW @ dz).reshape(W, Dm)
        dx, gb = B.backward(blk, cache, dflat)
        for k, v in gb.items(): g["block."+k] = v
        ge = np.zeros_like(emb); np.add.at(ge, win, dx); g["emb"] = ge
    return g

# 1. lr=0 loss vs the shipped model's own forward
l_block, cp = fwd(starts[0], blocked=True)
l_noblock, _ = fwd(starts[0], blocked=False)
print("1. TRANSFER CHECK")
print("   loss with block as saved (should be num_blocks=0 equivalent): %.6f" % l_block)
print("   loss bypassing the block entirely (shipped arithmetic):       %.6f" % l_noblock)
print("   difference: %.3e  -> %s" % (abs(l_block - l_noblock), "transfer works" if abs(l_block-l_noblock) < 1e-3 else "TRANSFER BROKEN"))

# 2. gradient norms per group
acc = {k: 0.0 for k in PARAMS}
for s in starts[:8]:
    l, cp = fwd(s, blocked=True)
    g = bwd(cp)
    for k in g:
        acc[k] += float(np.linalg.norm(g[k]))
print("2. GRADIENT MAGNITUDES over 8 windows (L2 norm, summed)")
for k in PARAMS:
    print("   %-12s %.3e" % (k, acc[k]))

# 3. does a small lr descend?
for lr in (1e-4, 1e-5):
    E = emb.copy(); C = cW.copy(); Cb = cb.copy(); A = aW.copy(); Ab = ab.copy()
    BK = {k: v.copy() for k, v in blk.items() if not k.startswith("_") and k != "alpha"}
    blk.update(BK)
    before = np.mean([fwd(s, blocked=True)[0] for s in starts[:4]])
    for step in range(5):
        acc2 = {k: 0.0 for k in PARAMS}
        for s in starts[:4]:
            l, cp = fwd(s, blocked=True)
            g = bwd(cp)
            for k in g: acc2[k] = acc2[k] + g[k] if isinstance(acc2[k], np.ndarray) or isinstance(g[k], np.ndarray) else acc2[k]
        for k in PARAMS:
            Pm[k] -= lr * acc2[k] / 4
    after = np.mean([fwd(s, blocked=True)[0] for s in starts[:4]])
    print("3. lr %.0e: loss %.6f -> %.6f after 5 steps  (%s)" % (lr, before, after, "DESCENDS" if after < before else "DOES NOT DESCEND"))
