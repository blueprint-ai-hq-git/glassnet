"""Pre-test: can a concept's answer row be restricted to a small set of semantically-near tokens and still predict? No training."""
import sys, os, json
import numpy as np
ROOT = "/run/media/yahya/HARD DISK 4/GlassNet"
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "lens/scripts"))
os.environ.setdefault("CHAT_DATA_DIR", os.path.join(ROOT, "data/chat/prepared_mix_ctrl_honest"))
os.chdir(ROOT)
import lens, chat_data

CK = "lens/runs/chat/nodirect1024_wide60_lam1.0_data4m_e12_s0_best.npz"
net = lens.load(CK, device="cpu")
z = np.load(CK, allow_pickle=True)
E = np.asarray(z["emb"], dtype=np.float64)
Wt = np.asarray(z["answer.W"], dtype=np.float64)
b = np.asarray(z["answer.b"], dtype=np.float64)
spec = json.load(open("lens/runs/chat/concept_spec_wide60.json"))
vocab = json.load(open("data/chat/prepared/vocab_v12000.json"))
vmap = {w: i for i, w in enumerate(vocab)}
En = E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-12)

d = chat_data.build(); ids, bounds, split = d["ids"], d["bounds"], d["split"]
Wn = int(net.W); st = []
for j in range(len(bounds) - 1):
    if split[j] != 1 or (bounds[j + 1] - bounds[j]) <= Wn + 2: continue
    st.extend(range(bounds[j], bounds[j + 1] - Wn - 2))
    if len(st) > 120000: break
rs = np.random.default_rng(2); rs.shuffle(st); st = np.array(st[:20000])
X = np.stack([ids[s:s + Wn] for s in st]); Y = np.array([ids[s + Wn] for s in st])
h = np.asarray(net.forward_arrays(X)["concepts"], dtype=np.float64)
print("windows %d | concepts %d | vocab %d" % (len(Y), len(spec["kept"]), len(vocab)))

own = [np.array([vmap[w] for w in c["words"] if w in vmap], dtype=np.int64) for c in spec["kept"]]
def evaluate(rows):
    lg = h @ rows + b
    acc = float((lg.argmax(axis=1) == Y).mean())
    mass = []
    for k in range(rows.shape[0]):
        if own[k].size == 0: continue
        r = rows[k]; m = r.max(); q = np.exp(r - m); q /= q.sum(); mass.append(q[own[k]].sum())
    return acc, float(np.median(mass)), float(np.abs(lg).max())

a, m, l = evaluate(Wt)
print("%-16s %-12s %-14s %-12s" % ("rows", "accuracy", "own-word mass", "max |logit|"))
print("%-16s %-12.4f %-14.4f %-12.1f" % ("trained dense", a, m, l))
# INSTRUMENT FIX (2026-11-16 10:47). The first version masked with -1e9 INSIDE the matrix multiply, which does not mask at all: a masked
# entry contributes -1e9 * h_c to every logit, so all logits became ~-5e10 and accuracy was 0.0002 for arithmetic reasons, not model reasons
# (the giveaway was max |logit| = 2.6e10). In an ADDITIVE model the correct restriction is ZERO outside the candidate set: those tokens simply
# receive no evidence from that concept.
for k in (50, 200, 1000):
    rows = np.zeros_like(Wt)
    for c in range(len(spec["kept"])):
        if own[c].size == 0: continue
        prot = E[own[c]].mean(axis=0); prot /= max(np.linalg.norm(prot), 1e-12)
        sims = En @ prot
        cand = np.argpartition(-sims, k)[:k]
        cand = np.union1d(cand, own[c]).astype(np.int64)
        vals = sims[cand]
        vals = (vals - vals.min()) / max(vals.max() - vals.min(), 1e-12)
        rows[c, cand] = vals
    # rescale to the trained rows' median norm so the comparison is about SUPPORT, not magnitude
    nt = np.median(np.linalg.norm(Wt, axis=1)); nr = np.median(np.linalg.norm(rows, axis=1))
    rows = rows * (nt / max(nr, 1e-12))
    a2, m2, l2 = evaluate(rows)
    print("%-16s %-12.4f %-14.4f %-12.1f" % ("slots k=%d" % k, a2, m2, l2))
