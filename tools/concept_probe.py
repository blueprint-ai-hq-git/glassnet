#!/usr/bin/env python3
"""Linear probe on the concept activations: is the next-token signal in h at all? Inference + our own SGD, no training loop."""
import sys, os, argparse, json, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "lens", "scripts")); os.chdir(ROOT)
os.environ.setdefault("CHAT_DATA_DIR", os.path.join(ROOT, "data", "chat", "prepared_mix_ctrl_honest"))

def build(ids, bounds, split, which, n, W_, seed):
    loc = np.diff(bounds)
    rng = np.random.default_rng(seed)
    convs = [j for j in range(len(bounds) - 1) if split[j] == which and loc[j] > W_]
    rng.shuffle(convs)
    starts = []
    for j in convs:
        s, e = bounds[j], bounds[j + 1]
        starts.extend(range(s, e - W_))
        if len(starts) >= n: break
    starts = np.array(starts[:n])
    X = np.stack([ids[p:p + W_] for p in starts]).astype(np.int64)
    y = np.array([ids[p + W_] for p in starts]).astype(np.int64)
    return X, y

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--train", type=int, default=20000)
    ap.add_argument("--test", type=int, default=2000)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--lr", type=float, default=0.5)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    import lens
    from lens import backend
    from lens.model import forward_arrays
    import chat_data

    d = chat_data.build()
    ids, bounds, split, vocab = d["ids"], d["bounds"], d["split"], d["vocab"]
    net = lens.load(os.path.join(ROOT, a.ckpt), device="cpu")

    def hs(X):
        out = []
        for i in range(0, len(X), 200):
            out.append(backend.to_cpu(forward_arrays(net, X[i:i + 200])["concepts"]).astype(np.float64))
        return np.vstack(out)

    Xtr, ytr = build(ids, bounds, split, 0, a.train, 32, 1)
    Xte, yte = build(ids, bounds, split, 1, a.test, 32, 0)
    Htr, Hte = hs(Xtr), hs(Xte)
    mu, sd = Htr.mean(axis=0), Htr.std(axis=0) + 1e-6
    A, B = (Htr - mu) / sd, (Hte - mu) / sd
    A = np.hstack([A, np.ones((len(A), 1))]); B = np.hstack([B, np.ones((len(B), 1))])
    V = 12002
    rng = np.random.default_rng(0)
    Wp = np.zeros((A.shape[1], V))
    keep = (ytr >= 0) & (ytr < V); ytr2 = ytr[keep]; A2 = A[keep]
    m = np.zeros_like(Wp); v = np.zeros_like(Wp)
    for t in range(1, a.steps + 1):
        i = rng.integers(0, len(A2), size=min(512, len(A2)))
        lg = A2[i] @ Wp
        lg -= lg.max(axis=1, keepdims=True)
        p = np.exp(lg); p /= p.sum(axis=1, keepdims=True)
        # BUGFIX: the gradient is dW = X^T (p - onehot)/n. The first version indexed the (37, V) weight gradient as if it were
        # per-sample, which raised "index 37 is out of bounds for axis 0 with size 37".
        p[np.arange(len(i)), ytr2[i]] -= 1.0
        g = A2[i].T @ p / len(i)
        m = 0.9 * m + 0.1 * g; v = 0.999 * v + 0.001 * g * g
        Wp -= a.lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    pred = (B @ Wp).argmax(axis=1)
    # A PROBE THAT DID NOT FIT CANNOT TEST ANYTHING. The first version ran 400 steps and scored 2.25% while predicting 185
    # distinct tokens, which is what an underfitted probe looks like - NOT evidence about the activations. So the probe is now
    # fitted until it clearly converges, and its TRAIN accuracy is reported beside the held-out number: if train accuracy is
    # high and test is low the information is not there (the probe merely memorised 20k rows); if train accuracy is also low
    # the probe never learned and the run says nothing.
    ptr = (A2 @ Wp).argmax(axis=1)
    tr_acc = 100 * float((ptr == ytr2).mean())
    # a second, easier question: can it tell apart the most frequent tokens at all?
    from collections import Counter
    common = [t for t, _ in Counter(ytr2.tolist()).most_common(200)]
    mask_te = np.isin(yte, common)
    sub_acc = 100 * float((pred[mask_te] == yte[mask_te]).mean()) if mask_te.any() else None
    top1 = 100 * float((yte == common[0]).mean())
    res = {"checkpoint": a.ckpt, "probe_train_positions": int(len(A2)), "probe_test_positions": int(len(yte)),
           "probe_train_acc_pct": tr_acc,
           "probe_acc_pct": 100 * float((pred == yte).mean()),
           "test_on_200_common_tokens_pct": sub_acc,
           "constant_most_common_baseline_pct": top1,
           "unk_base_rate_pct": 100 * float((yte == [i for i, w in enumerate(vocab) if w == "<unk>"][0]).mean()),
           "distinct_tokens_predicted": int(len(set(pred.tolist())))}
    print(json.dumps(res, indent=2))
    if a.out:
        open(os.path.join(ROOT, a.out), "w").write(json.dumps(res, indent=2) + "\n")

if __name__ == "__main__":
    main()
