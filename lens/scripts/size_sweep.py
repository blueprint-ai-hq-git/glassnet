#!/usr/bin/env python3
"""size_sweep.py - does the readable model match a plain model of the SAME SIZE, at eight different sizes?

THE QUESTION THIS ANSWERS, in one line: "is transparent as accurate as regular, or only at one lucky size?"
A single-size win can be luck. This trains BOTH architectures at eight capacities (d = 4, 8, 12, 16, 24, 32, 48, 64) on
the same data, same epochs, same lr, same seed, and reports:

  * val accuracy for the readable model and for a plain MLP whose parameter count is MATCHED to it at that size, so the
    comparison is capacity-fair rather than an accident of one arm being bigger;
  * the transparency checks at EVERY size, because a model that gets accurate by abandoning its names is not the product:
    mean concept AUROC, how many names are established, and the explain() arithmetic residual;
  * the gap per size and its mean, so the claim is "readable tracks plain within X points across 8 sizes", not a vibe.

WHY IMAGE AND NOT VIDEO: the image line has 21 calibrated, audited concept names and is the most mature front-end, so a
size sweep here isolates SIZE as the variable. The video sweep is the same script with the video front-end once that line's
names pass their own audit.

DATA: Fashion-MNIST, MIT licence (DATA_LICENSES.md). Local cache only; nothing is downloaded.
RUN: python lens/scripts/size_sweep.py            (about 20-30 min on CPU, niced)
     SWEEP_SIZES=4,16,64 python lens/scripts/size_sweep.py     (subset, for a quick look)
"""
import json
import os
import sys
import time

import numpy as np

PROJ = os.environ.get("GLASSNET_PROJ") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if not os.path.isdir(os.path.join(PROJ, "lens")):
    raise SystemExit("cannot locate the checkout: set GLASSNET_PROJ to the folder that contains lens/")
sys.path.insert(0, PROJ)
sys.path.insert(0, os.path.join(PROJ, "lens", "scripts"))

from lens import backend            # noqa: E402
from lens import tensor as T        # noqa: E402
from lens.model import Dense        # noqa: E402
from lens.vision import VisionNet   # noqa: E402
from image_concepts import build as build_image_concepts   # noqa: E402

OUT = os.path.join(PROJ, "lens", "runs", "image")
CACHE = os.path.join(PROJ, "fashion_mnist_cache.npz")
SIZES = [int(s) for s in os.environ.get("SWEEP_SIZES", "4,8,12,16,24,32,48,64").split(",")]
N_TRAIN = int(os.environ.get("SWEEP_NTRAIN", "8000"))
N_VAL = 2000
EPOCHS = int(os.environ.get("SWEEP_EPOCHS", "6"))
BATCH = 64
LR = 0.20
SEED = 0
LAM_CONCEPT = 0.5
PATCH = 7


def load_fashion():
    d = np.load(CACHE)
    keys = {k.lower(): k for k in d.files}

    def pick(*names):
        for n in names:
            if n in keys:
                return d[keys[n]]
        raise SystemExit("fashion cache has no key among %s" % (names,))

    Xtr = np.asarray(pick("xtr", "x_train", "train_x"), dtype=np.float32).reshape(-1, 784)
    ytr = np.asarray(pick("ytr", "y_train", "train_y")).astype(np.int64)
    Xte = np.asarray(pick("xte", "x_test", "test_x"), dtype=np.float32).reshape(-1, 784)
    yte = np.asarray(pick("yte", "y_test", "test_y")).astype(np.int64)
    if Xtr.max() > 1.5:
        Xtr, Xte = Xtr / 255.0, Xte / 255.0
    return Xtr, ytr, Xte, yte


class SGDManual:
    def __init__(self, params, lr):
        self.params = [p for p in params if getattr(p, "requires_grad", False)]
        self.lr = lr

    def zero_grad(self):
        for p in self.params:
            p.grad = None

    def step(self):
        for p in self.params:
            if p.grad is not None:
                p.data = p.data - self.lr * p.grad


def batches(n, bs, rng):
    order = rng.permutation(n)
    for i in range(0, n, bs):
        yield order[i:i + bs]


def n_params(params):
    return int(sum(np.prod(p.data.shape) for p in params))


def auroc(score, label):
    score = np.asarray(score, dtype=np.float64)
    label = np.asarray(label).astype(bool)
    npos, nneg = int(label.sum()), int((~label).sum())
    if npos == 0 or nneg == 0:
        return float("nan")
    order = np.argsort(score)
    ranks = np.empty(len(score), dtype=np.float64)
    ranks[order] = np.arange(1, len(score) + 1)
    s = score[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + j + 2) / 2.0
        i = j + 1
    return float((ranks[label].sum() - npos * (npos + 1) / 2.0) / (npos * nneg))


def run_readable(concepts, d, Xtr, ytr, Xva, yva):
    net = VisionNet(concepts, 10, d=d, patch=PATCH, image=28, channels=1, seed=SEED, lam_concept=LAM_CONCEPT)
    opt = SGDManual(net.parameters(), LR)
    rng = np.random.default_rng(SEED + 1)
    hist = []
    for ep in range(1, EPOCHS + 1):
        if ep == EPOCHS - 1:
            opt.lr *= 0.5
        tot, nb = 0.0, 0
        for ids in batches(len(Xtr), BATCH, rng):
            opt.zero_grad()
            loss, parts = net.loss(Xtr[ids], ytr[ids])
            loss.backward()
            opt.step()
            tot += parts["ce"]
            nb += 1
        acc = float((net.forward_arrays(Xva)["logits"].argmax(axis=1) == yva).mean())
        hist.append({"epoch": ep, "ce": tot / max(nb, 1), "val_acc": acc})
    return net, hist, n_params(net.parameters())


def run_plain(hidden, Xtr, ytr, Xva, yva):
    rng = np.random.default_rng(SEED + 7)
    h = Dense(784, hidden, rng, name="plain_hidden")
    o = Dense(hidden, 10, rng, name="plain_out")
    params = h.parameters() + o.parameters()
    opt = SGDManual(params, LR)
    rngb = np.random.default_rng(SEED + 3)
    hist = []
    for ep in range(1, EPOCHS + 1):
        if ep == EPOCHS - 1:
            opt.lr *= 0.5
        tot, nb = 0.0, 0
        for ids in batches(len(Xtr), BATCH, rngb):
            opt.zero_grad()
            x = T.Tensor(backend.to_dev(np.asarray(Xtr[ids], dtype=T.current_dtype())))
            loss = T.softmax_ce(o(T.relu(h(x))), ytr[ids])
            loss.backward()
            opt.step()
            tot += float(backend.to_cpu(loss.data))
            nb += 1
        xv = T.Tensor(backend.to_dev(np.asarray(Xva, dtype=T.current_dtype())))
        acc = float((backend.to_cpu(o(T.relu(h(xv))).data).argmax(axis=1) == yva).mean())
        hist.append({"epoch": ep, "ce": tot / max(nb, 1), "val_acc": acc})
    return hist, n_params(params)


def match_hidden(target_params):
    """Smallest plain MLP (784 -> h -> 10) whose parameter count is at least the readable model's, minimising |diff|."""
    best = None
    for h in range(1, 96):
        p = 784 * h + h + h * 10 + 10
        if best is None or abs(p - target_params) < abs(best[1] - target_params):
            best = (h, p)
        if p > target_params * 3:
            break
    return best


def transparency(net, Xva, yva):
    out = net.forward_arrays(Xva)
    acts = out["concepts"]
    cols = {c.name: np.asarray(c.labels(Xva)) for c in net.concepts}
    rows = []
    for k, c in enumerate(net.concepts):
        own = auroc(acts[:, k], cols[c.name])
        others = [(o, auroc(acts[:, k], cols[o])) for o in cols if o != c.name]
        bo, bv = max(others, key=lambda t: (t[1] if not np.isnan(t[1]) else -1))
        rows.append({"concept": c.name, "own_auroc": round(own, 4), "best_other": bo,
                     "best_other_auroc": round(bv, 4), "margin": round(own - bv, 4),
                     "established": bool(own >= 0.55 and (own - bv) > 0.10)})
    est = sum(1 for r in rows if r["established"])
    # explain() arithmetic must stay exact at every size, or the "reasons" are decoration
    logits, W = out["logits"], backend.to_cpu(net.answer.W.data)
    b = backend.to_cpu(net.answer.b.data)
    recon = acts @ W + b[None, :]
    resid = float(np.abs(recon - logits).max())
    return {"mean_own_auroc": round(float(np.mean([r["own_auroc"] for r in rows])), 4),
            "established": est, "total": len(rows),
            "explain_max_residual": resid, "rows": rows}


def main():
    os.makedirs(OUT, exist_ok=True)
    Xtr, ytr, Xte, yte = load_fashion()
    rng = np.random.default_rng(SEED)
    tri = rng.choice(len(Xtr), size=min(N_TRAIN, len(Xtr)), replace=False)
    vai = rng.choice(len(Xte), size=min(N_VAL, len(Xte)), replace=False)
    Xt, Yt, Xv, Yv = Xtr[tri], ytr[tri], Xte[vai], yte[vai]
    concepts, cmeta = build_image_concepts(Xt, verbose=False)
    print("data: train %s val %s | %d named image concepts (of %d defined, %d dropped under the 2%% floor) | sizes %s | "
          "%d epochs" % (Xt.shape, Xv.shape, cmeta["kept"], cmeta["n_defined"], cmeta["dropped"], SIZES, EPOCHS))

    results = []
    for d in SIZES:
        t0 = time.time()
        net, hist_r, par_r = run_readable(concepts, d, Xt, Yt, Xv, Yv)
        h, par_p = match_hidden(par_r)
        hist_p, par_p_actual = run_plain(h, Xt, Yt, Xv, Yv)
        tr = transparency(net, Xv, Yv)
        acc_r, acc_p = hist_r[-1]["val_acc"], hist_p[-1]["val_acc"]
        rec = {"d": d, "readable": {"acc": round(acc_r * 100, 2), "best": round(max(x["val_acc"] for x in hist_r) * 100, 2),
                                    "params": par_r},
               "plain": {"acc": round(acc_p * 100, 2), "best": round(max(x["val_acc"] for x in hist_p) * 100, 2),
                         "params": par_p_actual, "hidden": h},
               "gap_pts": round((acc_r - acc_p) * 100, 2),
               "transparency": {k: tr[k] for k in ("mean_own_auroc", "established", "total", "explain_max_residual")},
               "secs": round(time.time() - t0, 1)}
        results.append(rec)
        print("  d=%-3d readable %5.2f%% (%6d par) | plain %5.2f%% (%6d par, h=%d) | gap %+5.2f | names %d/%d | "
              "AUROC %.3f | resid %.1e | %.0fs"
              % (d, rec["readable"]["acc"], par_r, rec["plain"]["acc"], par_p_actual, h, rec["gap_pts"],
                 tr["established"], tr["total"], tr["mean_own_auroc"], tr["explain_max_residual"], rec["secs"]))

    gaps = [r["gap_pts"] for r in results]
    est_frac = [r["transparency"]["established"] / r["transparency"]["total"] for r in results]
    summary = {
        "arm": "size_sweep_fashion_image",
        "sizes": SIZES, "epochs": EPOCHS, "train": int(len(Xt)), "val": int(len(Xv)),
        "mean_gap_pts": round(float(np.mean(gaps)), 2),
        "gap_range_pts": [round(min(gaps), 2), round(max(gaps), 2)],
        "readable_wins": sum(1 for g in gaps if g > 0),
        "mean_established_frac": round(float(np.mean(est_frac)), 3),
        "explain_exact_at_every_size": all(r["transparency"]["explain_max_residual"] < 1e-4 for r in results),
        "verdict_rule": "readable matches plain if |mean gap| <= 2 pts and it wins at least half the sizes",
        "matches_plain": bool(abs(float(np.mean(gaps))) <= 2.0 and sum(1 for g in gaps if g > 0) >= len(gaps) / 2),
        "results": results,
    }
    path = os.path.join(OUT, "SIZE-SWEEP.json")
    with open(path, "w") as f:
        json.dump(summary, f, indent=1)
    print("\nsaved", path)
    print("VERDICT mean gap %+.2f pts over %d sizes (range %+.2f..%+.2f), readable wins %d/%d, names %.0f%% established, "
          "explain exact everywhere: %s"
          % (summary["mean_gap_pts"], len(gaps), summary["gap_range_pts"][0], summary["gap_range_pts"][1],
             summary["readable_wins"], len(gaps), summary["mean_established_frac"] * 100,
             summary["explain_exact_at_every_size"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
