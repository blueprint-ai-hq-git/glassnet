#!/usr/bin/env python3
"""What does the direct pathway cost? Evaluate a checkpoint with logits = h @ W + b (concept path only).

Predictions: lens/runs/DIRECT-PATH-COST-PREDICTIONS.txt. Inference only.

This is an UPPER BOUND on the cost of removing the direct path: the model was TRAINED with it, so a retrained model
without it may recover part of the loss. Reported as such, never as "the exact cost of removal".
"""
import sys, os, argparse, json, numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "lens", "scripts")); os.chdir(ROOT)
os.environ.setdefault("CHAT_DATA_DIR", os.path.join(ROOT, "data", "chat", "prepared_mix_ctrl_honest"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--positions", type=int, default=2000)
    ap.add_argument("--window", type=int, default=32)
    ap.add_argument("--out", default="lens/runs/DIRECT-PATH-COST.txt")
    a = ap.parse_args()

    import lens
    from lens import backend
    from lens.model import forward_arrays
    import chat_data

    d = chat_data.build()
    ids, bounds, split, vocab = d["ids"], d["bounds"], d["split"], d["vocab"]
    W_ = a.window
    n_conv = len(bounds) - 1

    # conversation end for each start position, so a target never comes from another conversation
    lens_of_conv = np.diff(bounds)
    ok_start = []
    rng = np.random.default_rng(0)
    val_convs = [j for j in range(n_conv) if split[j] == 1 and lens_of_conv[j] > W_]
    rng.shuffle(val_convs)
    for j in val_convs:
        s, e = bounds[j], bounds[j + 1]
        for p in range(s, e - W_):
            ok_start.append(p)
            if len(ok_start) >= a.positions:
                break
        if len(ok_start) >= a.positions:
            break
    starts = np.array(ok_start[:a.positions])
    X = np.stack([ids[p:p + W_] for p in starts]).astype(np.int64)
    y = np.array([ids[p + W_] for p in starts]).astype(np.int64)

    net = lens.load(os.path.join(ROOT, a.ckpt), device="cpu")
    Wm = backend.to_cpu(net.answer.W.data).astype(np.float64)
    b = backend.to_cpu(net.answer.b.data).astype(np.float64)

    out = {"checkpoint": a.ckpt, "positions": int(len(y))}
    preds_full, preds_conc, margins = [], [], []
    for i in range(0, len(X), 200):
        act = forward_arrays(net, X[i:i + 200])
        h = backend.to_cpu(act["concepts"]).astype(np.float64)
        lg = backend.to_cpu(act["logits"]).astype(np.float64)
        lc = h @ Wm + b
        preds_full.append(lg.argmax(axis=1))
        preds_conc.append(lc.argmax(axis=1))
        s = np.sort(lg, axis=1)
        margins.append(s[:, -1] - s[:, -2])
    pf = np.concatenate(preds_full); pc = np.concatenate(preds_conc); mg = np.concatenate(margins)

    acc_full = float((pf == y).mean())
    acc_conc = float((pc == y).mean())
    out.update({
        "acc_full_pct": 100 * acc_full,
        "acc_concept_only_pct": 100 * acc_conc,
        "loss_points": 100 * (acc_full - acc_conc),
        "kept_fraction_pct": 100 * (acc_conc / acc_full) if acc_full > 0 else None,
        "agreement_pct": 100 * float((pf == pc).mean()),
        "median_margin_full": float(np.median(mg)),
    })
    print(json.dumps(out, indent=2))
    open(os.path.join(ROOT, a.out), "w").write(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
