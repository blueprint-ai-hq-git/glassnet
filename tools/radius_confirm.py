import os
"""Confirm or kill the radius-1.0 accuracy point before it goes anywhere near a claim.

The sweep showed radius 1.0 at 18.68% vs 17.84% at the shipped 0.9, on 12 chunks (1,536 tokens). That is small enough to be noise, so it is re-measured here on
40 chunks (5,120 tokens) with the full guard set: entropy, sum(probs), top-1, accuracy - plus free-running accuracy and repetition, because a genuine memory change
should show up in the generation condition and not only in teacher-forced prediction.

Reported per chunk as well as aggregated, so the chunk-to-chunk spread is visible rather than hidden behind one mean.
"""
import json, numpy as np
P = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
W = P + "/data/chat/prepared_mix_ctrl_honest"
words = json.load(open(W + "/vocab_v12000.json")); UNK = words.index("<unk>")
z = np.load(P + "/lens/runs/chat/scan9_ep1500.npz", allow_pickle=False)
p0 = {k: v.astype(np.float64) for k, v in z.items() if k != "__meta__"}
ids = np.load(W + "/ids_v12000.npy", mmap_mode="r")
H = p0["Wh"].shape[0]; V = p0["Wa"].shape[1]; lnV = float(np.log(V))
CH, N = 128, 40; start = int(len(ids) * 0.97)

def with_radius(r):
    q = {k: v.copy() for k, v in p0.items()}
    rad = float(np.max(np.abs(np.linalg.eigvals(q["Wh"]))))
    q["Wh"] = q["Wh"] * (r / rad)
    return q

def teacher(p):
    accs = []; E = 0.0; TP = 0.0; tot = 0; sp = 0.0
    for c in range(N):
        s0 = start + c * CH
        x = np.asarray(ids[s0:s0 + CH], dtype=np.int64); y = np.asarray(ids[s0 + 1:s0 + CH + 1], dtype=np.int64)
        h = np.zeros(H); hs = []
        for i in x:
            h = np.tanh(p["emb"][i] @ p["Wx"] + h @ p["Wh"] + p["b"]); hs.append(h.copy())
        hs = np.array(hs)
        s = np.sqrt(np.mean(hs ** 2, axis=-1, keepdims=True) + 1e-8)
        lg = ((hs / s) * p["gain_ro"]) @ p["Wa"] + p["ba"]
        if "Wd" in p: lg = lg + np.maximum(p["emb"][x] @ p["Wd"], 0.0) @ p["emb"].T
        lg = lg.copy(); lg[:, UNK] = -1e9
        m = lg.max(axis=1, keepdims=True); e = np.exp(lg - m); pr = e / e.sum(axis=1, keepdims=True)
        a = int((pr.argmax(1) == y).sum()); accs.append(100 * a / len(y))
        accs[-1] = (a, len(y))
        E += float(-(pr * np.log(pr + 1e-300)).sum(axis=1).mean()) * len(y)
        TP += float(pr.max(axis=1).mean()) * len(y); sp += float(pr.sum(axis=1).mean()) * len(y); tot += len(y)
    acc = 100 * sum(a for a, _ in accs) / sum(n for _, n in accs)
    return acc, E / tot, TP / tot, sp / tot, [100 * a / n for a, n in accs]

def freerun(p, CTX=64, STEP=40, NST=8):
    ok = tot = 0; reps = []
    base = int(len(ids) * 0.97)
    for k in range(NST):
        s0 = base + k * 200 + (128 - CTX)
        ctx = np.asarray(ids[s0:s0 + CTX], dtype=np.int64)
        truth = np.asarray(ids[s0 + CTX:s0 + CTX + STEP], dtype=np.int64)
        h = np.zeros(H)
        for i in ctx: h = np.tanh(p["emb"][i] @ p["Wx"] + h @ p["Wh"] + p["b"])
        last = int(ctx[-1]); outs = []
        for t in range(STEP):
            s = np.sqrt(np.mean(h ** 2) + 1e-8)
            lg = ((h / s) * p["gain_ro"]) @ p["Wa"] + p["ba"]
            if "Wd" in p: lg = lg + np.maximum(p["emb"][last] @ p["Wd"], 0.0) @ p["emb"].T
            lg = lg.copy(); lg[UNK] = -1e9
            pred = int(lg.argmax()); outs.append(pred)
            ok += int(pred == truth[t]); tot += 1
            last = pred; h = np.tanh(p["emb"][pred] @ p["Wx"] + h @ p["Wh"] + p["b"])
        reps.append(1.0 - len(set(outs)) / STEP)
    return 100 * ok / tot, float(np.mean(reps))

print("%5s %9s %10s %9s %9s %14s %8s" % ("r", "acc%", "entropy", "top1", "sum(pr)", "free-run acc%", "rep"))
for r in (0.9, 1.0):
    q = with_radius(r)
    acc, E, TP, sp, per = teacher(q)
    fr, rep = freerun(q)
    print("%5.1f %8.2f%% %10.4f %9.4f %9.6f %13.2f%% %8.3f" % (r, acc, E, TP, sp, fr, rep))
    print("        per-chunk spread: min %.1f%% max %.1f%% sd %.2f" % (min(per), max(per), float(np.std(per))))
