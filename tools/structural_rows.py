"""Is meaning free if it is STRUCTURAL? Replace concept answer rows with directions built from their own words' embeddings.

row_c = normalize_to_trained_norm( mean(E[own_c]) @ E^T ). No training. Measures own-word mass and held-out accuracy.
"""
import sys, os, json
import numpy as np

ROOT = "/run/media/yahya/HARD DISK 4/GlassNet"
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "lens", "scripts"))
os.environ.setdefault("CHAT_DATA_DIR", os.path.join(ROOT, "data", "chat", "prepared_mix_ctrl_honest"))
os.chdir(ROOT)
import lens, chat_data

CK = "lens/runs/chat/nodirect1024_wide60_lam1.0_data4m_e12_s0_best.npz"
net = lens.load(CK, device="cpu")
d = chat_data.build()
ids, bounds, split, vocab = d["ids"], d["bounds"], d["split"], d["vocab"]
Wn = int(net.W)
spec = json.load(open("lens/runs/chat/concept_spec_wide60.json"))
words = [x["words"] for x in spec["kept"]]
vmap = {w: i for i, w in enumerate(vocab)}
own = [np.array([vmap[w] for w in ws if w in vmap], dtype=np.int64) for ws in words]

c = np.load(CK, allow_pickle=True)
E = np.asarray(c["emb"], dtype=np.float64)          # (V, d)
Wt = np.asarray(c["answer.W"], dtype=np.float64)    # (K, V)
b = np.asarray(c["answer.b"], dtype=np.float64)
print("emb %s | answer.W %s | concepts with ids: %d" % (E.shape, Wt.shape, sum(1 for o in own if o.size)))

st = []
for j in range(len(bounds) - 1):
    if split[j] != 1 or (bounds[j + 1] - bounds[j]) <= Wn + 2:
        continue
    st.extend(range(bounds[j], bounds[j + 1] - Wn - 2))
    if len(st) > 120000:
        break
rs = np.random.default_rng(2); rs.shuffle(st)
st = np.array(st[:20000])
X = np.stack([ids[s:s + Wn] for s in st]); Y = np.array([ids[s + Wn] for s in st])
h = np.asarray(net.forward_arrays(X)["concepts"], dtype=np.float64)
print("held-out windows: %d" % len(Y))

def own_mass(Wm):
    vals = []
    for k in range(Wm.shape[0]):
        if own[k].size == 0:
            continue
        r = Wm[k]; m = r.max(); q = np.exp(r - m); q /= q.sum()
        vals.append(q[own[k]].sum())
    return float(np.median(vals))

def acc(Wm):
    return float(((h @ Wm + b).argmax(axis=1) == Y).mean())

# structural rows, norm-matched to the trained rows so only DIRECTION is compared
Ws = np.zeros_like(Wt)
for k in range(Wt.shape[0]):
    if own[k].size == 0:
        Ws[k] = Wt[k]; continue
    proto = E[own[k]].mean(axis=0)
    row = proto @ E.T
    n_t, n_s = np.linalg.norm(Wt[k]), np.linalg.norm(row)
    Ws[k] = row * (n_t / max(n_s, 1e-12))

print("\n%-24s %-16s %-16s" % ("rows", "median own mass", "held-out acc"))
print("%-24s %-16.4f %-16.4f" % ("trained (baseline)", own_mass(Wt), acc(Wt)))
print("%-24s %-16.4f %-16.4f" % ("structural from own words", own_mass(Ws), acc(Ws)))
base, stg = acc(Wt), acc(Ws)
json.dump({"baseline_acc": base, "structural_acc": stg, "baseline_mass": own_mass(Wt),
           "structural_mass": own_mass(Ws), "windows": int(len(Y))},
          open("lens/runs/STRUCTURAL-ROWS.json", "w"), indent=1)
print("\nBLEND SWEEP (row = a*structural + (1-a)*trained):")
print("%-6s %-16s %-16s %-12s" % ("a", "median own mass", "held-out acc", "cost (pts)"))
blend = []
for aa in (0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0):
    Wb = aa * Ws + (1.0 - aa) * Wt
    mb, ab = own_mass(Wb), acc(Wb)
    blend.append((aa, mb, ab, 100.0 * (base - ab)))
    print("%-6.1f %-16.4f %-16.4f %-12.2f" % (aa, mb, ab, 100.0 * (base - ab)))
json.dump({"blend": blend}, open("lens/runs/BLEND.json", "w"), indent=1)

print("\nverdict inputs: S1 own_mass %.4f (>0.10) | S2 acc %.4f (<0.08) | drop %.2f points" % (
    own_mass(Ws), stg, 100.0 * (base - stg)))
