"""What does it COST to make concept answer rows mean something? Answers the fix arm's key question without retraining.

Optimises ONLY the answer matrix with the output-content term on the trained checkpoint, measuring own-word mass and held-out accuracy.
"""
import sys, os, json, argparse
import numpy as np

ROOT = "/run/media/yahya/HARD DISK 4/GlassNet"
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "lens", "scripts"))
os.environ.setdefault("CHAT_DATA_DIR", os.path.join(ROOT, "data", "chat", "prepared_mix_ctrl_honest"))
os.chdir(ROOT)
import lens, chat_data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="lens/runs/chat/nodirect1024_wide60_lam1.0_data4m_e12_s0_best.npz")
    ap.add_argument("--windows", type=int, default=20000)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--lr", type=float, default=0.02)
    a = ap.parse_args()
    net = lens.load(a.ckpt, device="cpu")
    d = chat_data.build()
    ids, bounds, split, vocab = d["ids"], d["bounds"], d["split"], d["vocab"]
    Wn = int(net.W)
    spec = json.load(open("lens/runs/chat/concept_spec_wide60.json"))
    words = [x["words"] for x in spec["kept"]]
    vmap = {w: i for i, w in enumerate(vocab)}
    own = [np.array([vmap[w] for w in ws if w in vmap], dtype=np.int64) for ws in words]

    def collect(which, seed):
        st = []
        for j in range(len(bounds) - 1):
            if split[j] != which or (bounds[j + 1] - bounds[j]) <= Wn + 2:
                continue
            st.extend(range(bounds[j], bounds[j + 1] - Wn - 2))
            if len(st) > a.windows * 6:
                break
        rng = np.random.default_rng(seed)
        rng.shuffle(st)
        st = np.array(st[:a.windows])
        X = np.stack([ids[s:s + Wn] for s in st])
        Y = np.array([ids[s + Wn] for s in st])
        h = net.forward_arrays(X)["concepts"]
        h = np.asarray(h, dtype=np.float64)
        return h, Y

    ht, Yt = collect(0, 1)     # optimisation sees these
    hv, Yv = collect(1, 2)     # measurement only here
    W = np.asarray(net.answer.W.data, dtype=np.float64).copy()
    b = np.asarray(net.answer.b.data, dtype=np.float64).copy()
    K, V = W.shape

    def own_mass(Wm):
        vals = []
        for k in range(K):
            if own[k].size == 0:
                continue
            r = Wm[k]; m = r.max(); q = np.exp(r - m); q /= q.sum()
            vals.append(q[own[k]].sum())
        return float(np.median(vals))

    def acc(h, Y, Wm):
        lg = h @ Wm + b
        return float((lg.argmax(axis=1) == Y).mean())

    base_mass = own_mass(W)
    base_acc = acc(hv, Yv, W)
    print("checkpoint %s" % os.path.basename(a.ckpt))
    print("baseline: own-word mass %.4f | held-out next-token acc %.4f (%d windows)" % (base_mass, base_acc, len(Yv)))
    print("\n%-8s %-14s %-14s %-10s" % ("weight", "own-word mass", "held-out acc", "cost (pts)"))
    rows = []
    for lam in (2.0, 8.0, 30.0):
        Wc = W.copy()
        for step in range(a.steps):
            g = np.zeros_like(Wc)
            used = 0
            for k in range(K):
                if own[k].size == 0:
                    continue
                used += 1
                r = Wc[k]; m = r.max(); q = np.exp(r - m); q /= q.sum()
                z = r[own[k]]; mz = z.max(); rr = np.exp(z - mz); rr /= rr.sum()
                g[k] = q
                g[k, own[k]] -= rr
            if used:
                g /= used
            Wc -= a.lr * lam * g
        m_after = own_mass(Wc)
        a_after = acc(hv, Yv, Wc)
        rows.append((lam, m_after, a_after, 100.0 * (base_acc - a_after)))
        print("%-8.1f %-14.4f %-14.4f %-10.2f" % (lam, m_after, a_after, 100.0 * (base_acc - a_after)))
    json.dump({"baseline_mass": base_mass, "baseline_acc": base_acc, "rows": rows,
               "ckpt": a.ckpt, "windows_val": int(len(Yv))}, open("lens/runs/ROW-COST.json", "w"), indent=1)


if __name__ == "__main__":
    main()
