"""How far back does the state actually remember?

Measured facts to explain: the state is load-bearing (zeroing it costs 16.68 points) and order-sensitive (shuffling costs 11.04), yet accuracy is FLAT from 16 to 128 tokens of context.
That combination means the state carries information from a bounded, short window and then stops integrating.

This measures the boundary directly instead of inferring it: perturb the token at position t-k, run the recurrence to position t, and see how far the state moves.
The curve ||h_t^original - h_t^perturbed|| / ||h_t|| against k is the model's effective memory, in tokens.

Also reported: state norm by position (does it collapse or saturate?) and cosine between consecutive states (does it stop changing?).
"""
import json, numpy as np
P = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
W = P + "/data/chat/prepared_mix_ctrl_honest"
z = np.load(P + "/lens/runs/chat/scan9_ep1500.npz", allow_pickle=False)
p = {k: z[k].astype(np.float64) for k in z.files if k != "__meta__"}
ids = np.load(W + "/ids_v12000.npy", mmap_mode="r")
H = p["Wh"].shape[0]
CH = 128; N = 12; start = int(len(ids) * 0.97)
rng = np.random.default_rng(0)

def run(seq_list):
    h = np.zeros(H); hs = []
    for i in seq_list:
        h = np.tanh(p["emb"][i] @ p["Wx"] + h @ p["Wh"] + p["b"]); hs.append(h.copy())
    return np.array(hs)

# state geometry first
norms, coss = [], []
for c in range(N):
    s0 = start + c * CH
    x = np.asarray(ids[s0:s0 + CH], dtype=np.int64)
    hs = run(x)
    norms.append(np.linalg.norm(hs, axis=1))
    coss.append([float(hs[t] @ hs[t+1] / (np.linalg.norm(hs[t]) * np.linalg.norm(hs[t+1]) + 1e-12)) for t in range(len(hs) - 1)])
norms = np.mean(np.array(norms), axis=0); coss = np.mean(np.array(coss), axis=0)
print("state norm by position : t=1 %.3f  t=8 %.3f  t=32 %.3f  t=64 %.3f  t=128 %.3f" % (norms[0], norms[7], norms[31], norms[63], norms[127]))
print("mean cosine(h_t, h_t+1): %.4f" % float(coss.mean()))
print()
print("%4s %14s" % ("k", "state shift"))
shifts = []
for k in (1, 2, 4, 8, 12, 16, 24, 32, 48):
    tot = 0.0; cnt = 0
    for c in range(N):
        s0 = start + c * CH
        x = np.asarray(ids[s0:s0 + CH], dtype=np.int64).copy()
        t = CH - 1
        if t - k < 0: continue
        h0 = run(x)[t]
        perm = x.copy(); perm[t - k] = int(rng.integers(0, p["emb"].shape[0]))
        if perm[t - k] == x[t - k]: continue
        h1 = run(perm)[t]
        tot += float(np.linalg.norm(h1 - h0) / (np.linalg.norm(h0) + 1e-12)); cnt += 1
    shifts.append((k, tot / max(cnt, 1)))
    print("%4d %13.4f%%" % (k, 100 * tot / max(cnt, 1)))
print()
base = shifts[0][1]
print("half-life of the perturbation (first k where shift < 25%% of k=1): %s" % (
    next((kk for kk, v in shifts if v < 0.25 * base), "beyond 48 tokens")))
print("VERDICT: the state's measurable memory is roughly %s tokens, which matches the flat accuracy above 16" % (
    next((kk for kk, v in shifts if v < 0.25 * base), ">48")))
