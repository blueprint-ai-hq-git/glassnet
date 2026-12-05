"""How much of our shipped model actually runs through the 53 named concepts?

This is the comparison's follow-up question: a normal transformer mixes tokens through attention and a wide MLP, while our model mixes them ONLY through 53 numbers.
That claim is testable. For each concept, zero its activation and measure the loss increase in bits per token. Then zero all of them, which leaves the model with
nothing but answer.b - the floor the architecture cannot go below.

If a handful of concepts carry everything and the rest are dead weight, the bottleneck is narrower than 53 and yesterday's breadth ceiling has a mechanism, not
just a correlation.
"""
import json, numpy as np

P = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
D = P + "/data/chat/prepared_mix_ctrl_honest"
CK = P + "/lens/runs/chat/nodirect1024_wide60_lam1.0_data4m_e12_s0_best.npz"
N_WIN = 2000
rng = np.random.default_rng(0)

vocab = json.load(open(D + "/vocab_v12000.json"))
w2i = {}
for i, w in enumerate(vocab):
    w2i.setdefault(w, i)
unk = w2i.get("<unk>", 0)
toks = open(P + "/data/models/val_text.txt").read().split()
ids = np.array([w2i.get(t, unk) for t in toks], dtype=np.int64)

d = np.load(CK, allow_pickle=True)
emb, cW, cb, aW, ab = d["emb"], d["concept.W"], d["concept.b"], d["answer.W"], d["answer.b"]
meta = json.loads(str(d["__meta__"]))
names = [c.get("name", "c%d" % i) for i, c in enumerate(meta.get("concepts", []))]
Dm, V = emb.shape[1], emb.shape[0]
W = cW.shape[0] // Dm
K = cW.shape[1]

starts = rng.integers(0, len(ids) - W - 1, size=N_WIN)
win = np.stack([ids[s:s + W] for s in starts])
tgt = ids[starts + W]
x = emb[win].reshape(N_WIN, W * Dm)
h_all = 1.0 / (1.0 + np.exp(-(x @ cW + cb)))          # (N, K)

def bits(h):
    logits = h @ aW + ab
    logits = logits - logits.max(axis=1, keepdims=True)
    lse = np.log(np.exp(logits).sum(axis=1))
    return float(((lse - logits[np.arange(len(h)), tgt]) / np.log(2.0)).mean())

base = bits(h_all)
floor_none = bits(np.zeros_like(h_all))
deltas = []
for k in range(K):
    h = h_all.copy()
    h[:, k] = 0.0
    deltas.append(bits(h) - base)
deltas = np.array(deltas)
order = np.argsort(-deltas)

mean_act = h_all.mean(axis=0)
print("windows: %d | concepts: %d" % (N_WIN, K))
print("bits/token with all concepts : %.4f" % base)
print("bits/token with NONE (bias only, the floor): %.4f  (+%.4f, +%.1f%%)" % (floor_none, floor_none - base, 100 * (floor_none - base) / base))
print()
print("MOST load-bearing concepts (loss increase when zeroed):")
for i in order[:8]:
    print("  %-24s %+.5f bits/token  (mean activation %.3f)" % (names[i] if i < len(names) else "c%d" % i, deltas[i], mean_act[i]))
print()
print("LEAST load-bearing:")
for i in order[-8:]:
    print("  %-24s %+.5f bits/token  (mean activation %.3f)" % (names[i] if i < len(names) else "c%d" % i, deltas[i], mean_act[i]))
print()
print("concepts whose removal costs less than 0.001 bits: %d of %d" % (int((deltas < 0.001).sum()), K))
print("concepts whose removal costs more than 0.05 bits : %d of %d" % (int((deltas > 0.05).sum()), K))
print("share of total concept importance held by the top 5: %.1f%%" % (100 * deltas[order[:5]].sum() / deltas.sum()))
