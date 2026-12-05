"""The trainer renormalises Wh to a target spectral radius AFTER EVERY STEP. That is the memory ceiling.

lens/scan_batched.py:54 renorm_recurrent rescales Wh to `target`, and lens/scripts/train_scan9.py:46 calls it every step with TARGET_RADIUS=0.9. A spectral radius below 1
means every step CONTRACTS a perturbation, so memory decay is imposed by construction rather than chosen by the gradient.

This measures, on the existing checkpoint and with no training, what radius r would give:
   - the k=16 perturbation shift (memory; the gate is 10%)
   - held-out accuracy and entropy (must not fall apart)
The docstring warns that radius 3.4 saturates tanh and makes the model input-blind, so there is a ceiling too: report accuracy alongside so the trade is visible.
"""
import json, numpy as np
P = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
W = P + "/data/chat/prepared_mix_ctrl_honest"
words = json.load(open(W + "/vocab_v12000.json")); UNK = words.index("<unk>")
p0 = {k: v.astype(np.float64) for k, v in np.load(P + "/lens/runs/chat/scan9_ep1500.npz", allow_pickle=False).items() if k != "__meta__"}
ids = np.load(W + "/ids_v12000.npy", mmap_mode="r")
H = p0["Wh"].shape[0]; V = p0["Wa"].shape[1]
CH = 128; N = 12; start = int(len(ids) * 0.97)
rng = np.random.default_rng(0)
r_now = float(np.max(np.abs(np.linalg.eigvals(p0["Wh"]))))
print("checkpoint's current spectral radius: %.4f (trainer target 0.9)" % r_now)

def set_radius(p, r):
    Wm = p["Wh"]
    rad = float(np.max(np.abs(np.linalg.eigvals(Wm))))
    p["Wh"] = Wm * (r / rad) if rad > 0 else Wm
    return p

def evaluate(p, radius):
    q = {k: v.copy() for k, v in p.items()}
    set_radius(q, radius)
    A = tot = 0; E = 0.0
    for c in range(N):
        s0 = start + c * CH
        x = np.asarray(ids[s0:s0 + CH], dtype=np.int64); y = np.asarray(ids[s0 + 1:s0 + CH + 1], dtype=np.int64)
        h = np.zeros(H); hs = []
        for i in x:
            h = np.tanh(q["emb"][i] @ q["Wx"] + h @ q["Wh"] + q["b"]); hs.append(h.copy())
        hs = np.array(hs)
        s = np.sqrt(np.mean(hs ** 2, axis=-1, keepdims=True) + 1e-8)
        lg = ((hs / s) * q["gain_ro"]) @ q["Wa"] + q["ba"]
        if "Wd" in q: lg = lg + np.maximum(q["emb"][x] @ q["Wd"], 0.0) @ q["emb"].T
        lg = lg.copy(); lg[:, UNK] = -1e9
        m = lg.max(axis=1, keepdims=True); e = np.exp(lg - m); pr = e / e.sum(axis=1, keepdims=True)
        A += int((pr.argmax(1) == y).sum()); tot += len(y)
        E += float(-(pr * np.log(pr + 1e-300)).sum(axis=1).mean()) * len(y)
    return 100 * A / tot, E / tot

def shift16(q, radius):
    qq = {k: v.copy() for k, v in q.items()}
    set_radius(qq, radius)
    tot = 0.0; cnt = 0
    for c in range(N):
        s0 = start + c * CH
        base = np.asarray(ids[s0:s0 + CH], dtype=np.int64).copy()
        def run(seq):
            h = np.zeros(H); out = []
            for i in seq:
                h = np.tanh(qq["emb"][i] @ qq["Wx"] + h @ qq["Wh"] + qq["b"]); out.append(h.copy())
            return np.array(out)
        h0 = run(base)
        perm = base.copy(); perm[CH - 1 - 16] = int(rng.integers(0, V))
        h1 = run(perm)
        tot += float(np.linalg.norm(h1[CH - 1] - h0[CH - 1]) / (np.linalg.norm(h0[CH - 1]) + 1e-12)); cnt += 1
    return 100 * tot / cnt

print()
print("%6s %14s %11s %10s" % ("radius", "k=16 shift", "acc%", "entropy"))
for rad in (0.9, 1.0, 1.2, 1.5, 2.0, 2.5, 3.4):
    a, e = evaluate(p0, rad)
    s16 = shift16(p0, rad)
    print("%6.1f %13.3f%% %10.2f%% %10.4f" % (rad, s16, a, e))
