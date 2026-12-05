#!/usr/bin/env python3
"""Decompose the no-direct model's predictions into bias / concepts / both, and measure diversity and entropy."""
import sys, os, argparse, json, numpy as np
from collections import Counter
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "lens", "scripts")); os.chdir(ROOT)
os.environ.setdefault("CHAT_DATA_DIR", os.path.join(ROOT, "data", "chat", "prepared_mix_ctrl_honest"))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--positions", type=int, default=2000)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    import lens
    from lens import backend
    from lens.model import forward_arrays
    import chat_data

    d = chat_data.build(); ids, bounds, split, vocab = d["ids"], d["bounds"], d["split"], d["vocab"]
    loc = np.diff(bounds); rng = np.random.default_rng(0)
    val = [j for j in range(len(bounds) - 1) if split[j] == 1 and loc[j] > 32]; rng.shuffle(val)
    starts = []
    for j in val:
        s, e = bounds[j], bounds[j + 1]; starts.extend(range(s, e - 32))
        if len(starts) >= a.positions: break
    starts = np.array(starts[:a.positions])
    X = np.stack([ids[p:p + 32] for p in starts]).astype(np.int64)
    y = np.array([ids[p + 32] for p in starts])

    net = lens.load(os.path.join(ROOT, a.ckpt), device="cpu")
    Wm = backend.to_cpu(net.answer.W.data).astype(np.float64)
    b = backend.to_cpu(net.answer.b.data).astype(np.float64)
    full, conc, fire = [], [], []
    ent = []
    for i in range(0, len(X), 200):
        act = forward_arrays(net, X[i:i + 200])
        h = backend.to_cpu(act["concepts"]).astype(np.float64)
        lg = backend.to_cpu(act["logits"]).astype(np.float64)
        full.append(lg.argmax(axis=1)); conc.append((h @ Wm).argmax(axis=1))
        fire.append((h > 0.5).sum(axis=1))
        p = np.exp(lg - lg.max(axis=1, keepdims=True)); p /= p.sum(axis=1, keepdims=True)
        ent.append(-(p * np.log(p + 1e-12)).sum(axis=1))
    pf = np.concatenate(full); pc = np.concatenate(conc); f = np.concatenate(fire); e = np.concatenate(ent)
    pb = np.full(len(y), int(np.argmax(b)))
    res = {
        "checkpoint": a.ckpt, "positions": int(len(y)),
        "acc_full_pct": round(100 * float((pf == y).mean()), 2),
        "acc_bias_only_pct": round(100 * float((pb == y).mean()), 2),
        "acc_concept_only_pct": round(100 * float((pc == y).mean()), 2),
        "distinct_full": int(len(set(pf.tolist()))),
        "distinct_bias_only": int(len(set(pb.tolist()))),
        "distinct_concept_only": int(len(set(pc.tolist()))),
        "bias_agreement_with_full_pct": round(100 * float((pb == pf).mean()), 2),
        "concept_agreement_with_full_pct": round(100 * float((pc == pf).mean()), 2),
        "mean_entropy_nats": round(float(e.mean()), 4),
        "median_concepts_firing": float(np.median(f)),
        "max_bias": round(float(b.max()), 4), "second_bias": round(float(np.sort(b)[-2]), 4),
    }
    print(json.dumps(res, indent=2))
    if a.out:
        open(os.path.join(ROOT, a.out), "w").write(json.dumps(res, indent=2) + "\n")

if __name__ == "__main__":
    main()
