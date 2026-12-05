ROOT = os.path.dirname(os.path.abspath(__file__))  # resolved from this file; no machine path
import os
"""Does a TRAINED gated cell hold memory to 16 steps? The pre-registered question (docs/history/CELL-CERTIFIED.md).

Setup, deliberately minimal so the answer is about the cell and nothing else:
  - input x_t = the shipped checkpoint's embedding of token t (frozen; the cell has no say in it)
  - state c_t comes only from lens/cell.py (linear carry, gated, certified backward) - NO tanh on the carry
  - readout: logits = c_t @ Wc + bc, trained from scratch
  - loss: cross entropy on the next token
  - NO spectral clamp anywhere: the cell's carry is multiplicative and the gates decide its own scale

Then the gate, measured exactly as in every other arm: perturb the INPUT at t-16 and see how far c_t moves.
"""
import sys, json, time, argparse, numpy as np
sys.path.insert(0, ROOT)
from lens import cell as C

P = ROOT
W = P + "/data/chat/prepared_mix_ctrl_honest"
ap = argparse.ArgumentParser()
ap.add_argument("--steps", type=int, default=150)
ap.add_argument("--batch", type=int, default=6)
ap.add_argument("--T", type=int, default=64)
ap.add_argument("--lr", type=float, default=3e-3)
a = ap.parse_args()

words = json.load(open(W + "/vocab_v12000.json")); UNK = words.index("<unk>")
emb = np.load(P + "/lens/runs/chat/scan9_ep1500.npz", allow_pickle=False)["emb"].astype(np.float64)
ids = np.load(W + "/ids_v12000.npy", mmap_mode="r")
V, d = emb.shape
H = 64
rng = np.random.default_rng(0)
p = C.init(d, H, seed=0)
Wc = (rng.standard_normal((H, V)) * 0.2)   # 0.02 left the logits near zero, so the loss sat at ln(V) and nothing moved
bc = np.zeros(V)

def run_batch(chunks, train=True, lr=0.0):
    global Wc, bc          # assigning to these below made them local, and the first run died on it
    B, L = chunks.shape
    tot = 0.0; correct = 0; n = 0
    gP = {k: np.zeros_like(v) for k, v in p.items()}
    gWc = np.zeros_like(Wc); gbc = np.zeros_like(bc)
    for b in range(B):
        toks = chunks[b]
        xs = emb[toks[:-1]]
        cs, cache = C.forward(p, xs, H)
        lg = cs @ Wc + bc
        lg = lg.copy(); lg[:, UNK] = -1e9
        y = toks[1:]
        m = lg.max(axis=1, keepdims=True); e = np.exp(lg - m); pr = e / e.sum(axis=1, keepdims=True)
        w = (y != UNK).astype(np.float64); w = w / max(w.sum(), 1.0)
        loss = float(-(w * np.log(pr[np.arange(len(y)), y] + 1e-12)).sum())
        tot += loss
        correct += int(((pr.argmax(1) == y) & (w > 0)).sum()); n += int((w > 0).sum())
        if train:
            dl = pr.copy(); dl[np.arange(len(y)), y] -= 1.0; dl *= w[:, None]
            gWc += cs.T @ dl; gbc += dl.sum(0)
            dcs = dl @ Wc.T
            g = C.backward(p, cache, dcs)
            for k in gP: gP[k] += g[k]
    if train:
        for k in p: p[k] -= lr * gP[k] / B
        Wc -= lr * gWc / B; bc -= lr * gbc / B
    return tot / B, 100 * correct / max(n, 1)

print("emb scale: mean|emb| %.4f sd %.4f | cell input scale %.4f" % (np.abs(emb).mean(), emb.std(), np.abs(emb).mean() * np.sqrt(d)))
print("cell: d=%d H=%d V=%d | T=%d batch=%d lr=%.1e | NO spectral clamp" % (d, H, V, a.T, a.batch, a.lr), flush=True)
t0 = time.time()
for st in range(1, a.steps + 1):
    chunks = np.stack([np.asarray(ids[int(rng.integers(0, 200000)) :][:a.T + 1], dtype=np.int64) for _ in range(a.batch)])
    lr = a.lr * (1.0 - 0.8 * (st - 1) / max(1, a.steps - 1))
    loss, acc = run_batch(chunks, True, lr)
    if st % 25 == 0 or st == 1:
        print("step %3d/%d loss %.4f acc %.2f%% lr %.5f (%.0fs)" % (st, a.steps, loss, acc, lr, time.time() - t0), flush=True)

def shift(k):
    base_s = int(len(ids) * 0.97)
    tot = 0.0; reps = 6
    for r_i in range(reps):
        s0 = base_s + r_i * 300
        toks = np.asarray(ids[s0:s0 + a.T], dtype=np.int64)
        xs = emb[toks]
        cs0, _ = C.forward(p, xs, H)
        xs2 = xs.copy(); xs2[-1 - k] = xs2[-1 - k] + rng.standard_normal(d) * float(np.std(xs))
        cs1, _ = C.forward(p, xs2, H)
        tot += float(np.linalg.norm(cs1[-1] - cs0[-1]) / (np.linalg.norm(cs0[-1]) + 1e-12))
    return 100 * tot / reps

print(flush=True)
print("MEMORY AFTER TRAINING")
for k in (1, 4, 8, 16, 24):
    print("   k=%2d  shift %6.2f%%" % (k, shift(k)))
print()
print("GATE: k=16 above 10% (untrained cell 3.10%, tanh carry 1.719%)")
