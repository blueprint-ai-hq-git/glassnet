#!/usr/bin/env python3
"""Why does the concept-only path collapse? Compare it against the bias alone, and look at the answer weights."""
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
    lens_of_conv = np.diff(bounds)
    rng = np.random.default_rng(0)
    val_convs = [j for j in range(len(bounds) - 1) if split[j] == 1 and lens_of_conv[j] > W_]
    rng.shuffle(val_convs)
    starts = []
    for j in val_convs:
        s, e = bounds[j], bounds[j + 1]
        starts.extend(range(s, e - W_))
        if len(starts) >= a.positions: break
    starts = np.array(starts[:a.positions])
    X = np.stack([ids[p:p + W_] for p in starts]).astype(np.int64)
    y = np.array([ids[p + W_] for p in starts]).astype(np.int64)

    net = lens.load(os.path.join(ROOT, a.ckpt), device="cpu")
    Wm = backend.to_cpu(net.answer.W.data).astype(np.float64)
    b = backend.to_cpu(net.answer.b.data).astype(np.float64)

    pred_bias = int(np.argmax(b))
    acc_bias = float((y == pred_bias).mean())

    conc_preds, own, contrib_max, bias_max = [], [], [], []
    for i in range(0, len(X), 200):
        act = forward_arrays(net, X[i:i + 200])
        h = backend.to_cpu(act["concepts"]).astype(np.float64)
        lc = h @ Wm + b
        conc_preds.append(lc.argmax(axis=1))
        yb = y[i:i + 200]                                    # BUGFIX: the full y was indexed with a 200-row batch
        own.append(lc.max(axis=1) - lc[np.arange(lc.shape[0]), yb])
        contrib_max.append(np.abs(h @ Wm).max(axis=1))
        bias_max.append(np.full(lc.shape[0], np.abs(b).max()))
    pc = np.concatenate(conc_preds)
    acc_conc = float((pc == y).mean())
    from collections import Counter
    cnt = Counter(pc.tolist())
    out = {
        "checkpoint": a.ckpt, "positions": int(len(y)),
        "acc_concept_only_pct": 100 * acc_conc,
        "acc_bias_only_pct": 100 * acc_bias,
        "bias_top_token": vocab[pred_bias] if pred_bias < len(vocab) else str(pred_bias),
        "distinct_tokens_predicted": len(cnt),
        "top5_predicted": [(vocab[t] if t < len(vocab) else str(t), n) for t, n in cnt.most_common(5)],
        "top1_share_pct": 100 * cnt.most_common(1)[0][1] / len(pc),
        "median_concept_contrib_max": float(np.median(np.concatenate(contrib_max))),
        "median_bias_abs_max": float(np.median(bias_max)),
        "median_true_token_deficit": float(np.median(np.concatenate(own))),
    }
    out["bias_vs_concept_gap_pts"] = out["acc_concept_only_pct"] - out["acc_bias_only_pct"]
    print(json.dumps(out, indent=2))
    if a.out:
        open(os.path.join(ROOT, a.out), "w").write(json.dumps(out, indent=2) + "\n")

if __name__ == "__main__":
    main()
