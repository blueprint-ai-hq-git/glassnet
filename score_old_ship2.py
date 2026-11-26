"""Score the REAL old model: concept layer PLUS the direct route, exactly as lens/model.py builds it.

lens/model.py, lines 448 and 514-529:
    h       = sigmoid(concept(x))                       # the named concept layer
    logits  = h @ answer.W + answer.b                   # answers through the concepts
    logits += relu(x @ dmix) @ emb.T                    # PLUS a direct route straight from the window, tied to the embeddings

The 2.2M ship I scored first has no `dmix`, so it cannot reproduce the 24.58% number - it is a smaller arm, and my two earlier
scorers were reconstructing only half the architecture. That is why they scored below random, which no trained model can do.
This scores the 14.7M-class ship with both routes.
"""
import json
import glob
import os

import numpy as np

P = "/run/media/yahya/HARD DISK 4/GlassNet"
IDS = P + "/data/chat/prepared_mix_ctrl_honest/ids_v12000.npy"
CANDS = [P + "/lens/runs/chat/direct1024_d512_s0_best.npz"]


def score(path, n_windows=4000):
    z = np.load(path, allow_pickle=True)
    meta = json.loads(str(z["__meta__"]))
    V = int(meta.get("V", 12000)); D = int(meta.get("D", 128)); W = int(meta.get("W", 32))
    emb = z["emb"].astype(np.float32)
    cW = z["concept.W"].astype(np.float32); cb = z["concept.b"].astype(np.float32)
    aW = z["answer.W"].astype(np.float32); ab = z["answer.b"].astype(np.float32)
    dmix = z["dmix"].astype(np.float32) if "dmix" in z.files else None
    tot = sum(z[k].size for k in z.files if k != "__meta__")
    print("%s" % os.path.basename(path))
    print("  V=%d D=%d window=%d concepts=%d direct_route=%s params=%s"
          % (V, D, W, cW.shape[1], dmix is not None, format(tot, ",")))
    if dmix is not None:
        print("  dmix shape %s (input %d -> %d), emb.T %s" % (dmix.shape, W * D, dmix.shape[1], (emb.shape[1], emb.shape[0])))
    ids = np.asarray(np.load(IDS, mmap_mode="r")[:600000], dtype=np.int64)
    ids = np.where(ids < V, ids, 1)
    he = ids[int(len(ids) * 0.9):]
    rng = np.random.default_rng(5)
    starts = rng.integers(0, len(he) - W - 1, size=n_windows)
    top1 = top5 = n = 0
    nats = 0.0
    for i in range(0, len(starts), 200):
        s = starts[i:i + 200]
        x = np.stack([he[j:j + W] for j in s])
        y = np.array([he[j + W] for j in s])
        flat = emb[x].reshape(len(s), W * D)
        logits = (1.0 / (1.0 + np.exp(-(flat @ cW + cb)))) @ aW + ab
        if dmix is not None:
            logits = logits + np.maximum(flat @ dmix, 0) @ emb.T
        logits -= logits.max(axis=1, keepdims=True)
        p = np.exp(logits); p /= p.sum(axis=1, keepdims=True)
        nats += float(-np.log(p[np.arange(len(s)), y] + 1e-12).mean()) * len(s)
        top1 += int((logits.argmax(axis=1) == y).sum())
        top5 += int((np.argsort(-logits, axis=1)[:, :5] == y[:, None]).any(axis=1).sum())
        n += len(s)
    print("  held-out next-token accuracy %.2f%% | top-5 %.2f%% | loss %.4f nats (random %.4f), %s windows"
          % (100.0 * top1 / n, 100.0 * top5 / n, nats / n, float(np.log(V)), format(n, ",")))
    return {"path": os.path.basename(path), "params": int(tot), "acc": 100.0 * top1 / n,
            "top5": 100.0 * top5 / n, "nats": nats / n, "random_nats": float(np.log(V)),
            "direct_route": dmix is not None}


out = []
for c in CANDS:
    if os.path.exists(c):
        out.append(score(c))
    else:
        print("missing:", c)
if out:
    os.makedirs(P + "/lens/runs", exist_ok=True)
    with open(P + "/lens/runs/OLD-MODEL-RESCORED.json", "w") as f:
        json.dump(out, f, indent=1)
    print("\nsaved lens/runs/OLD-MODEL-RESCORED.json")
