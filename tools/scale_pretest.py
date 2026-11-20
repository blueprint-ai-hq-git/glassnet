"""Scale pre-test: multiply only the structural rows of a real checkpoint by a constant and measure what happens. No training."""
import sys, os, argparse, json
import numpy as np
ROOT = "/run/media/yahya/HARD DISK 4/GlassNet"
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "lens/scripts"))
os.environ.setdefault("CHAT_DATA_DIR", os.path.join(ROOT, "data/chat/prepared_mix_ctrl_honest"))
os.chdir(ROOT)
import lens, chat_data

ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", required=True); ap.add_argument("--scales", default="10,30,70,150"); a = ap.parse_args()
net = lens.load(a.ckpt, device="cpu")
if not getattr(net, "structural_answer", False):
    print("not structural"); sys.exit(0)
E = np.asarray(net.emb.data, dtype=np.float64); M = np.asarray(net._Mmat.data, dtype=np.float64)
b = np.asarray(net.answer.b.data, dtype=np.float64)
struct = (M @ E) @ E.T
corr = np.asarray(net.ans_A.data, dtype=np.float64) @ np.asarray(net.ans_B.data, dtype=np.float64) if net.ans_A is not None else np.zeros_like(struct)
spec = json.load(open("lens/runs/chat/concept_spec_wide60.json"))
vocab = json.load(open("data/chat/prepared/vocab_v12000.json"))
vmap = {w: i for i, w in enumerate(vocab)}

d = chat_data.build(); ids, bounds, split = d["ids"], d["bounds"], d["split"]
Wn = int(net.W); st = []
for j in range(len(bounds) - 1):
    if split[j] != 1 or (bounds[j + 1] - bounds[j]) <= Wn + 2: continue
    st.extend(range(bounds[j], bounds[j + 1] - Wn - 2))
    if len(st) > 120000: break
rs = np.random.default_rng(2); rs.shuffle(st); st = np.array(st[:20000])
X = np.stack([ids[s:s + Wn] for s in st]); Y = np.array([ids[s + Wn] for s in st])
h = np.asarray(net.forward_arrays(X)["concepts"], dtype=np.float64)

own = [np.array([vmap[w] for w in c["words"] if w in vmap], dtype=np.int64) for c in spec["kept"]]
def stats(rows, sc):
    # INSTRUMENT FIX (2026-11-16 10:18): the first version took the norms from the UNSCALED struct/corr, so the share printed 0.9985 at
    # every scale - it was measuring the wrong object. The share must use the SCALED structural norm, which is what the row actually contains.
    ns = np.linalg.norm(sc * struct, axis=1); nc = np.linalg.norm(corr, axis=1)
    share = float(np.median(nc ** 2 / (ns ** 2 + nc ** 2 + 1e-30)))
    mass = []
    for k in range(rows.shape[0]):
        if own[k].size == 0: continue
        r = rows[k]; m = r.max(); q = np.exp(r - m); q /= q.sum(); mass.append(q[own[k]].sum())
    lg = h @ rows + b
    acc = float((lg.argmax(axis=1) == Y).mean())
    return share, float(np.median(mass)), acc, float(np.abs(lg).max())
print("windows %d | checkpoint %s" % (len(Y), os.path.basename(a.ckpt)))
print("%-8s %-14s %-14s %-12s %-12s" % ("scale", "corr share", "own-word mass", "accuracy", "max |logit|"))
rows0 = struct + corr
s0, m0, a0, l0 = stats(rows0, 1.0)
print("%-8.1f %-14.4f %-14.4f %-12.4f %-12.1f" % (1.0, s0, m0, a0, l0))
for sc in [float(x) for x in a.scales.split(",")]:
    rows = sc * struct + corr
    s, m, acc, lm = stats(rows, sc)
    print("%-8.1f %-14.4f %-14.4f %-12.4f %-12.1f" % (sc, s, m, acc, lm))
