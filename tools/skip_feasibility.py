"""Feasibility check for a selective memory path, before building any arm.

The global clamp at radius 0.9 contracts perturbations every step, and raising it to 3.4 saturates tanh. The proposed mechanism is a CARRY path that holds information without amplifying
everything: h_{t+1} = tanh(x Wx + h Wh + b) + beta * h_t. beta = 0 is the current model; beta = 1 carries the state forward untouched.

These weights were trained with beta = 0, so accuracy is expected to degrade - this is NOT an arm and makes no accuracy claim. It answers one question: can a carry path hold information to
16 steps without the saturation that radius 3.4 caused? If yes, the mechanism is worth an arm. If the carry also destroys accuracy before it buys memory, the whole family is in trouble.
"""
import json, numpy as np
P = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
W = P + "/data/chat/prepared_mix_ctrl_honest"
words = json.load(open(W + "/vocab_v12000.json")); UNK = words.index("<unk>")
p = {k: v.astype(np.float64) for k, v in np.load(P + "/lens/runs/chat/scan9_ep1500.npz", allow_pickle=False).items() if k != "__meta__"}
ids = np.load(W + "/ids_v12000.npy", mmap_mode="r")
H = p["Wh"].shape[0]; V = p["Wa"].shape[1]
CH, N = 128, 20; start = int(len(ids) * 0.97)
rng = np.random.default_rng(0)

def step(h, i, beta):
    return np.tanh(p["emb"][i] @ p["Wx"] + h @ p["Wh"] + p["b"]) + beta * h

def run(seq, beta):
    h = np.zeros(H); out = []
    for i in seq:
        h = step(h, i, beta); out.append(h.copy())
    return np.array(out)

def evaluate(beta):
    A = tot = 0; E = 0.0; nrm = 0.0
    for c in range(N):
        s0 = start + c * CH
        x = np.asarray(ids[s0:s0 + CH], dtype=np.int64); y = np.asarray(ids[s0 + 1:s0 + CH + 1], dtype=np.int64)
        hs = run(x, beta); nrm += float(np.linalg.norm(hs, axis=1).mean())
        s = np.sqrt(np.mean(hs ** 2, axis=-1, keepdims=True) + 1e-8)
        lg = ((hs / s) * p["gain_ro"]) @ p["Wa"] + p["ba"]
        if "Wd" in p: lg = lg + np.maximum(p["emb"][x] @ p["Wd"], 0.0) @ p["emb"].T
        lg = lg.copy(); lg[:, UNK] = -1e9
        m = lg.max(axis=1, keepdims=True); e = np.exp(lg - m); pr = e / e.sum(axis=1, keepdims=True)
        A += int((pr.argmax(1) == y).sum()); tot += len(y)
        E += float(-(pr * np.log(pr + 1e-300)).sum(axis=1).mean()) * len(y)
    return 100 * A / tot, E / tot, nrm / N

def shift16(beta):
    tot = 0.0; cnt = 0
    for c in range(N):
        s0 = start + c * CH
        base = np.asarray(ids[s0:s0 + CH], dtype=np.int64).copy()
        h0 = run(base, beta)
        perm = base.copy(); perm[CH - 1 - 16] = int(rng.integers(0, V))
        h1 = run(perm, beta)
        tot += float(np.linalg.norm(h1[CH - 1] - h0[CH - 1]) / (np.linalg.norm(h0[CH - 1]) + 1e-12)); cnt += 1
    return 100 * tot / cnt

print("%6s %14s %10s %10s %10s" % ("beta", "k=16 shift", "acc%", "entropy", "state norm"))
for beta in (0.0, 0.2, 0.4, 0.6, 0.8, 0.9):
    s16 = shift16(beta); a, e, nrm = evaluate(beta)
    print("%6.1f %13.3f%% %9.2f%% %10.4f %10.2f" % (beta, s16, a, e, nrm))
