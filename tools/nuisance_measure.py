"""Measure the code/maths co-factor with a DATA-DRIVEN nuisance set instead of a hand-written keyword list.

Splits training conversations by symbol density, scores tokens by code-vs-prose frequency ratio, takes the top-N as the nuisance set, then
reports how much of each concept's promoted mass falls on it. Read-only: nothing is trained or modified.
"""
import sys, os, json
import numpy as np

ROOT = "/run/media/yahya/HARD DISK 4/GlassNet"
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "lens", "scripts"))
os.environ.setdefault("CHAT_DATA_DIR", os.path.join(ROOT, "data", "chat", "prepared_mix_ctrl_honest"))
os.chdir(ROOT)
import chat_data

d = chat_data.build()
ids, bounds, split, vocab = d["ids"], d["bounds"], d["split"], d["vocab"]
V = len(vocab)
n_conv = len(bounds) - 1
tr = [j for j in range(n_conv) if split[j] == 0]
# symbol density per training conversation
dens = np.zeros(n_conv)
for j in tr:
    seg = ids[bounds[j]:bounds[j + 1]]
    if len(seg) == 0:
        continue
    sym = np.array([1 if (not any(ch.isalnum() for ch in (vocab[t] or ""))) else 0 for t in seg[:2000]])
    dens[j] = sym.mean()
vals = dens[tr]
lo, hi = np.quantile(vals, 0.25), np.quantile(vals, 0.75)
prose_c = 0; code_c = 0
prose_h = np.zeros(V, dtype=np.int64); code_h = np.zeros(V, dtype=np.int64)
for j in tr:
    seg = ids[bounds[j]:bounds[j + 1]][:2000]
    if len(seg) == 0:
        continue
    if dens[j] <= lo:
        prose_h += np.bincount(seg, minlength=V); prose_c += 1
    elif dens[j] >= hi:
        code_h += np.bincount(seg, minlength=V); code_c += 1
ratio = ((code_h + 1.0) / (code_h.sum() + V)) / ((prose_h + 1.0) / (prose_h.sum() + V))
N = 2000
top = np.argsort(ratio)[::-1][:N]
nuis = set(top.tolist())
print("conversations: prose quartile %d, code quartile %d | nuisance set: top %d tokens by code/prose ratio" % (prose_c, code_c, N))
print("examples of the data-driven nuisance set: %s" % " ".join(repr(vocab[t]) for t in top[:20]))
HAND = set("""python import def self print arr sqrt frac pi solve equation sides unit answer param public list
    return class while for if else elif none true false lambda int str float range len sum max min abs round
    alpha beta gamma delta theta sigma mu var let const function void null nil end begin""".split())
hand_in = {w for w in HAND if w in vocab}
hand_hit = {w for w in hand_in if vocab.index(w) in nuis}
print("hand list: %d tokens present in vocab, %d of them inside the data-driven set (%.0f%%)" % (
    len(hand_in), len(hand_hit), 100.0 * len(hand_hit) / max(1, len(hand_in))))
c = np.load("lens/runs/chat/nodirect1024_wide60_lam1.0_data4m_e12_s0_best.npz", allow_pickle=True)
W = c["answer.W"].astype(np.float64)
spec = json.load(open("lens/runs/chat/concept_spec_wide60.json"))
names = [x["name"] for x in spec["kept"]]
words = {x["name"]: set(x["words"]) for x in spec["kept"]}
vmap = {w: i for i, w in enumerate(vocab)}
shares = []
for i, nm in enumerate(names[:W.shape[0]]):
    row = np.abs(W[i]); tot = row.sum()
    nu = row[list(nuis)].sum() / tot
    own_ids = [vmap[w] for w in words.get(nm, set()) if w in vmap]
    own = row[own_ids].sum() / tot if own_ids else 0.0
    shares.append((nm, nu, own))
nu_arr = np.array([s[1] for s in shares])
print("\nmedian share of a concept's promoted mass on the nuisance set: %.3f" % float(np.median(nu_arr)))
print("median share on the concept's OWN trained words           : %.3f" % float(np.median([s[2] for s in shares])))
print("\nworst five concepts by nuisance share:")
for nm, nu, own in sorted(shares, key=lambda x: -x[1])[:5]:
    print("  %-22s nuisance %.3f   own words %.3f" % (nm, nu, own))
json.dump({"nuisance_size": N, "hand_overlap_pct": 100.0 * len(hand_hit) / max(1, len(hand_in)),
           "median_nuisance_share": float(np.median(nu_arr)),
           "median_own_share": float(np.median([s[2] for s in shares])),
           "worst": [{"name": n, "nuisance": u, "own": o} for n, u, o in sorted(shares, key=lambda x: -x[1])[:5]]},
          open("lens/runs/NUISANCE.json", "w"), indent=1)
