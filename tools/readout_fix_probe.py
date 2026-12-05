#!/usr/bin/env python3
"""Is the next-token signal buried in the concept logits, or absent? Four post-hoc readout repairs, inference only."""
import sys, os, argparse, json, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "lens", "scripts")); os.chdir(ROOT)
os.environ.setdefault("CHAT_DATA_DIR", os.path.join(ROOT, "data", "chat", "prepared_mix_ctrl_honest"))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--positions", type=int, default=2000)
    ap.add_argument("--window", type=int, default=32)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    import lens
    from lens import backend
    from lens.model import forward_arrays
    import chat_data

    d = chat_data.build()
    ids, bounds, split, vocab = d["ids"], d["bounds"], d["split"], d["vocab"]
    W_ = a.window
    loc = np.diff(bounds)
    rng = np.random.default_rng(0)
    val = [j for j in range(len(bounds) - 1) if split[j] == 1 and loc[j] > W_]
    rng.shuffle(val)
    starts = []
    for j in val:
        s, e = bounds[j], bounds[j + 1]
        starts.extend(range(s, e - W_))
        if len(starts) >= a.positions: break
    starts = np.array(starts[:a.positions])
    X = np.stack([ids[p:p + W_] for p in starts]).astype(np.int64)
    y = np.array([ids[p + W_] for p in starts]).astype(np.int64)

    net = lens.load(os.path.join(ROOT, a.ckpt), device="cpu")
    Wm = backend.to_cpu(net.answer.W.data).astype(np.float64)
    b = backend.to_cpu(net.answer.b.data).astype(np.float64)
    unk = [i for i, w in enumerate(vocab) if w == "<unk>"]
    u = unk[0] if unk else None

    blocks = []
    for i in range(0, len(X), 200):
        act = forward_arrays(net, X[i:i + 200])
        h = backend.to_cpu(act["concepts"]).astype(np.float64)
        blocks.append(h @ Wm + b)
    LC = np.vstack(blocks)                     # (n, V) concept-only logits

    def acc(pred):
        return 100.0 * float((pred == y).mean())

    res = {"checkpoint": a.ckpt, "positions": int(len(y))}
    res["baseline"] = acc(LC.argmax(axis=1))

    if u is not None:
        lc2 = LC.copy(); lc2[:, u] = -np.inf
        res["no_unk"] = acc(lc2.argmax(axis=1))
        centred = LC - LC.mean(axis=0, keepdims=True)
        res["centred"] = acc(centred.argmax(axis=1))
        c2 = centred.copy(); c2[:, u] = -np.inf
        res["no_unk_centred"] = acc(c2.argmax(axis=1))
    z = (LC - LC.mean(axis=1, keepdims=True)) / (LC.std(axis=1, keepdims=True) + 1e-9)
    res["zrow"] = acc(z.argmax(axis=1))
    res["full_model_acc_pct"] = 28.25 if "d512" in a.ckpt else 29.30
    res["half_of_full"] = res["full_model_acc_pct"] / 2
    print(json.dumps(res, indent=2))
    if a.out:
        open(os.path.join(ROOT, a.out), "w").write(json.dumps(res, indent=2) + "\n")

if __name__ == "__main__":
    main()
