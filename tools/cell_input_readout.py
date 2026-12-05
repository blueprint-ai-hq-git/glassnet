ROOT = os.path.dirname(os.path.abspath(__file__))  # resolved from this file; no machine path
import os
"""The pre-registered change: the readout sees the CURRENT INPUT as well as the state.

Why: the cell harness sat at exactly uniform because consecutive states were nearly identical (cosine 0.9414 -> 0.9650), so the readout saw the same vector everywhere. Giving the readout the
current token embedding alongside the state lets it be position-specific while the state carries long-range information.

    logits = concat(c_t, x_t) @ Wc + bc      (was: c_t @ Wc)

GATE, fixed before this run (docs/history/STATE-TOO-CONSTANT.md):
    next-token accuracy ABOVE 5%  AND  consecutive-state cosine BELOW 0.90
FALSIFIER: accuracy still ~0% with the input present => the state's flatness is not the cause; abandon this harness rather than re-scaling it again.
Composition is certified (11/11 parameters), so the gradient path is not the excuse.
"""
import sys, json, time, argparse, numpy as np
sys.path.insert(0, ROOT)
from lens import cell as C

P = ROOT
W = P + "/data/chat/prepared_mix_ctrl_honest"
ap = argparse.ArgumentParser()
ap.add_argument("--steps", type=int, default=200)
ap.add_argument("--batch", type=int, default=6)
ap.add_argument("--T", type=int, default=64)
ap.add_argument("--lr", type=float, default=2e-3)
a = ap.parse_args()

words = json.load(open(W + "/vocab_v12000.json")); UNK = words.index("<unk>")
emb = np.load(P + "/lens/runs/chat/scan9_ep1500.npz", allow_pickle=False)["emb"].astype(np.float64)
ids = np.load(W + "/ids_v12000.npy", mmap_mode="r")
V, d = emb.shape; H = 64
rng = np.random.default_rng(0)
p = C.init(d, H, seed=0)
Wc = (rng.standard_normal((H + d, V)) * 0.05)
bc = np.zeros(V)

def fwd(toks):
    xs = emb[toks[:-1]]
    cs, cache = C.forward(p, xs, H)
    feat = np.concatenate([cs, xs], axis=1)          # (T, H+d) - state AND current input
    return cs, cache, feat, feat @ Wc + bc

def run(chunks, lr=None):
    global Wc, bc
    B = chunks.shape[0]
    gP = {k: np.zeros_like(v) for k, v in p.items()}
    gWc = np.zeros_like(Wc); gbc = np.zeros_like(bc)
    tot = 0.0; ok = 0; n = 0
    for b in range(B):
        toks = chunks[b]
        cs, cache, feat, lg = fwd(toks)
        lg = lg.copy(); lg[:, UNK] = -1e9
        y = toks[1:]
        m = lg.max(axis=1, keepdims=True); e = np.exp(lg - m); pr = e / e.sum(axis=1, keepdims=True)
        w = (y != UNK).astype(np.float64); w = w / max(w.sum(), 1.0)
        tot += float(-(w * np.log(pr[np.arange(len(y)), y] + 1e-12)).sum())
        ok += int(((pr.argmax(1) == y) & (w > 0)).sum()); n += int((w > 0).sum())
        if lr is not None:
            dl = pr.copy(); dl[np.arange(len(y)), y] -= 1.0; dl *= w[:, None]
            gWc += feat.T @ dl; gbc += dl.sum(0)
            g = C.backward(p, cache, (dl @ Wc.T)[:, :H])      # only the state half flows into the cell
            for k in gP: gP[k] += g[k]
    if lr is not None:
        for k in p: p[k] -= lr * gP[k] / B
        Wc -= lr * gWc / B; bc -= lr * gbc / B
    return tot / B, 100 * ok / max(n, 1)

def state_cos(chunk):
    cs, _, _, _ = fwd(chunk)
    return float(np.mean([cs[t] @ cs[t+1] / (np.linalg.norm(cs[t]) * np.linalg.norm(cs[t+1]) + 1e-12) for t in range(len(cs) - 1)]))

hold = np.stack([np.asarray(ids[int(len(ids) * 0.97) + k * 400:][:a.T + 1], dtype=np.int64) for k in range(4)])
t0 = time.time()
print("readout sees [c_t ; x_t] | H=%d d=%d V=%d T=%d | steps=%d lr=%.1e" % (H, d, V, a.T, a.steps, a.lr), flush=True)
h_loss, h_acc = run(hold)
print("HELD-OUT at start: loss %.4f acc %.2f%% | state cosine %.4f" % (h_loss, h_acc, state_cos(hold[0])), flush=True)
for st in range(1, a.steps + 1):
    ch = np.stack([np.asarray(ids[int(rng.integers(0, 200000)):][:a.T + 1], dtype=np.int64) for _ in range(a.batch)])
    lr = a.lr * (1.0 - 0.8 * (st - 1) / max(1, a.steps - 1))
    tr_loss, tr_acc = run(ch, lr)
    if st % 50 == 0:
        h_loss, h_acc = run(hold)
        print("step %3d train loss %.4f acc %.2f%% | HELD-OUT loss %.4f acc %.2f%% cosine %.4f (%.0fs)" % (
            st, tr_loss, tr_acc, h_loss, h_acc, state_cos(hold[0]), time.time() - t0), flush=True)
h_loss, h_acc = run(hold); cos = state_cos(hold[0])
print()
print("FINAL: held-out acc %.2f%% | cosine %.4f" % (h_acc, cos))
gate = h_acc > 5.0 and cos < 0.90
print("GATE (>5%% acc AND cosine <0.90): %s" % ("PASS" if gate else "FAIL"))
print("VERDICT: %s" % ("input-in-readout fixes the harness" if h_acc > 5.0 else
                       "FALSIFIER FIRED - accuracy still near zero with the input present; abandon this harness rather than re-scale it"))
