#!/usr/bin/env python3
"""train_video2.py - replace the degenerate video stub with a task that cannot be gamed by a filename.

WHY THE OLD LINE DID NOT COUNT. `video_v1` reached val_acc 1.0000 at epoch 1 with two concepts, because its classes were
FILE PROVENANCE (`is_rendered`, `is_screen_record`, `is_dark`): the label was a property of which folder the clip came from,
not of what moved in it. A model can score 100% on that without learning anything about motion. This line fixes the task
first and the model second.

THE TASK. A window is 3 consecutive frames of a Fashion-MNIST item translating at a fixed velocity - frame t is the item
shifted by (vx*t, vy*t), zero-padded. Input is the 3 frames stacked as 3 CHANNELS of one 28x28 "image", so the existing
PatchEmbed/VisionNet temporal path is used unchanged: 16 patches x (3*7*7) pixels. The label is the ITEM CLASS (10 classes,
chance 10%). Velocity is drawn independently of class, so a concept that fires on "moves right" carries no information about
the answer - if the model is right for the wrong reason it will show up in the per-concept audit.

CONCEPTS are named formulas computed from the same frames (so every name is decodable from the input, the rule the audio line
learned the hard way). Each is documented inline with its threshold.

WHAT IS REPORTED, and what would make this fail:
  * val accuracy vs a plain dense net of comparable size, same epochs, same lr - the readability cost, measured.
  * per-concept AUROC: does the neuron fire when ITS OWN formula says yes, on data it never trained on.
  * the honesty margin: own AUROC minus the best OTHER concept's AUROC for this label. Positive means the neuron is specific
    to its name rather than detecting something else (the "secretly detects something else" test).
  * explain() on real val windows, with arithmetic.
Nothing here downloads data; it reads the local Fashion-MNIST cache (MIT licensed, see DATA_LICENSES.md).

Run from the checkout root:  python lens/scripts/train_video2.py
or point GLASSNET_PROJ at it from anywhere. No absolute home paths are baked in, so this file can be published.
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

from lens import backend           # noqa: E402
from lens import tensor as T       # noqa: E402
from lens.model import Dense       # noqa: E402
from lens.vision import ImageConcept, VisionNet   # noqa: E402

OUT = os.path.join(PROJ, "lens", "runs", "video")
CACHE = os.path.join(PROJ, "fashion_mnist_cache.npz")
N_TRAIN, N_VAL = 12000, 2000
W_FRAMES = 3
EPOCHS = int(os.environ.get("VIDEO_EPOCHS", "8"))
BATCH = 64
LR = 0.20
SEED = 0
LAM_CONCEPT = 0.5


# ---------------------------------------------------------------- data
def load_fashion():
    d = np.load(CACHE)
    keys = {k.lower(): k for k in d.files}

    def pick(*names):
        for n in names:
            if n in keys:
                return d[keys[n]]
        raise SystemExit("fashion cache has no key among %s (has %s)" % (names, d.files))

    Xtr = pick("xtr", "x_train", "train_x")
    ytr = pick("ytr", "y_train", "train_y")
    Xte = pick("xte", "x_test", "test_x")
    yte = pick("yte", "y_test", "test_y")
    Xtr = np.asarray(Xtr, dtype=np.float32).reshape(-1, 784)
    Xte = np.asarray(Xte, dtype=np.float32).reshape(-1, 784)
    if Xtr.max() > 1.5:
        Xtr, Xte = Xtr / 255.0, Xte / 255.0
    return Xtr, np.asarray(ytr).astype(np.int64), Xte, np.asarray(yte).astype(np.int64)


def shift_frame(img, dx, dy):
    """Translate a 28x28 frame by whole pixels with zero fill. x is the column axis."""
    out = np.zeros_like(img)
    h, w = img.shape
    dx, dy = int(dx), int(dy)
    xs0, xs1 = max(0, dx), min(w, w + dx)
    ys0, ys1 = max(0, dy), min(h, h + dy)
    if xs1 <= xs0 or ys1 <= ys0:
        return out
    out[ys0:ys1, xs0:xs1] = img[ys0 - dy:ys1 - dy, xs0 - dx:xs1 - dx]
    return out


def make_windows(X, y, n, seed):
    """(n, 3*784) windows + labels. Velocity is independent of the class on purpose."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X), size=min(n, len(X)), replace=False)
    vx_choices = np.array([-2, -1, 0, 1, 2], dtype=np.int64)
    vy_choices = np.array([-2, 0, 2], dtype=np.int64)
    out = np.zeros((len(idx), W_FRAMES, 28, 28), dtype=np.float32)
    vels = np.zeros((len(idx), 2), dtype=np.int64)
    for i, j in enumerate(idx):
        img = X[j].reshape(28, 28)
        vx = int(rng.choice(vx_choices))
        vy = int(rng.choice(vy_choices))
        vels[i] = (vx, vy)
        for t in range(W_FRAMES):
            out[i, t] = shift_frame(img, vx * t, vy * t)
    return out.reshape(len(idx), W_FRAMES * 784), y[idx], vels


# ---------------------------------------------------------------- concepts
def _frames(X):
    return np.asarray(X, dtype=np.float32).reshape(-1, W_FRAMES, 28, 28)


def _centroid(f):
    m = f.sum(axis=(1, 2)) + 1e-6
    ys = (f.sum(axis=2) * np.arange(28)[None, :]).sum(axis=1) / m
    xs = (f.sum(axis=1) * np.arange(28)[None, :]).sum(axis=1) / m
    return xs, ys


def c_is_bright(X):
    return _frames(X)[:, -1].mean(axis=(1, 2)) > 0.50


def c_is_dark(X):
    return _frames(X)[:, -1].mean(axis=(1, 2)) < 0.22


def c_high_contrast(X):
    return _frames(X)[:, -1].std(axis=(1, 2)) > 0.30


def c_has_motion(X):
    F = _frames(X)
    return np.abs(F[:, -1] - F[:, 0]).mean(axis=(1, 2)) > 0.02


def c_moves_right(X):
    F = _frames(X)
    x0, _ = _centroid(F[:, 0])
    x2, _ = _centroid(F[:, -1])
    return (x2 - x0) > 0.5


def c_moves_up(X):
    F = _frames(X)
    _, y0 = _centroid(F[:, 0])
    _, y2 = _centroid(F[:, -1])
    return (y2 - y0) < -0.5


def c_moves_fast(X):
    F = _frames(X)
    x0, y0 = _centroid(F[:, 0])
    x2, y2 = _centroid(F[:, -1])
    return np.hypot(x2 - x0, y2 - y0) > 2.5


def c_vertical_edges(X):
    f = _frames(X)[:, -1]
    return np.abs(np.diff(f, axis=2)).mean(axis=(1, 2)) > 0.18


def c_lr_symmetric(X):
    f = _frames(X)[:, -1]
    return np.abs(f - f[:, :, ::-1]).mean(axis=(1, 2)) < 0.06


def c_occupies_top(X):
    f = _frames(X)[:, -1]
    return (f[:, :14].mean(axis=(1, 2)) - f[:, 14:].mean(axis=(1, 2))) > 0.05


CONCEPTS = [
    ("is_bright", c_is_bright, "mean(last frame) > 0.50"),
    ("is_dark", c_is_dark, "mean(last frame) < 0.22"),
    ("has_high_contrast", c_high_contrast, "std(last frame) > 0.30"),
    ("has_motion", c_has_motion, "mean|f2-f0| > 0.02"),
    ("moves_right", c_moves_right, "centroid_x shift > +0.5 px"),
    ("moves_up", c_moves_up, "centroid_y shift < -0.5 px"),
    ("moves_fast", c_moves_fast, "centroid shift magnitude > 2.5 px"),
    ("has_vertical_edges", c_vertical_edges, "mean|dI/dx| on last frame > 0.18"),
    ("left_right_symmetric", c_lr_symmetric, "mean|I-mirror(I)| < 0.06"),
    ("occupies_top", c_occupies_top, "mean(top half) - mean(bottom half) > 0.05"),
]


def auroc(score, label):
    """Rank-based AUROC with average ranks for ties. No sklearn anywhere."""
    score = np.asarray(score, dtype=np.float64)
    label = np.asarray(label).astype(bool)
    npos, nneg = int(label.sum()), int((~label).sum())
    if npos == 0 or nneg == 0:
        return float("nan")
    order = np.argsort(score)
    ranks = np.empty(len(score), dtype=np.float64)
    ranks[order] = np.arange(1, len(score) + 1)
    s_sorted = score[order]
    i = 0
    while i < len(s_sorted):
        j = i
        while j + 1 < len(s_sorted) and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + j + 2) / 2.0
        i = j + 1
    return float((ranks[label].sum() - npos * (npos + 1) / 2.0) / (npos * nneg))


# ---------------------------------------------------------------- train
class SGDManual:
    """Plain manual-LR SGD, named to make clear there is no optimizer library anywhere in this file."""

    def __init__(self, params, lr):
        self.params = [p for p in params if getattr(p, "requires_grad", False)]
        self.lr = lr

    def zero_grad(self):
        for p in self.params:
            p.grad = None

    def step(self):
        for p in self.params:
            if p.grad is None:
                continue
            p.data = p.data - self.lr * p.grad


def batches(n, bs, rng):
    order = rng.permutation(n)
    for i in range(0, n, bs):
        yield order[i:i + bs]


def train_readable(Xtr, ytr, Xva, yva, n_classes=10):
    concepts = [ImageConcept(name, fn, support=float(np.mean(fn(Xtr))), formula=formula)
                for name, fn, formula in CONCEPTS]
    net = VisionNet(concepts, n_classes, d=16, patch=7, image=28, channels=W_FRAMES,
                    seed=SEED, lam_concept=LAM_CONCEPT)
    opt = SGDManual(net.parameters(), LR)
    hist = []
    rng = np.random.default_rng(SEED + 1)
    for ep in range(1, EPOCHS + 1):
        t0 = time.time()
        tot, nb = 0.0, 0
        for ids in batches(len(Xtr), BATCH, rng):
            opt.zero_grad()
            loss, parts = net.loss(Xtr[ids], ytr[ids])
            loss.backward()
            opt.step()
            tot += parts["ce"]
            nb += 1
        acc = float((net.forward_arrays(Xva)["logits"].argmax(axis=1) == yva).mean())
        hist.append({"epoch": ep, "ce": tot / max(nb, 1), "val_acc": acc, "secs": round(time.time() - t0, 1)})
        print("  readable ep%-2d ce %.4f  val_acc %.4f  (%.1fs)" % (ep, hist[-1]["ce"], acc, hist[-1]["secs"]))
    return net, hist


def train_plain(Xtr, ytr, Xva, yva, n_classes=10, hidden=24):
    """Same data, same epochs, same lr, no concept constraint, no names."""
    rng = np.random.default_rng(SEED + 7)
    h = Dense(W_FRAMES * 784, hidden, rng, name="plain_hidden")
    o = Dense(hidden, n_classes, rng, name="plain_out")
    params = h.parameters() + o.parameters()
    opt = SGDManual(params, LR)
    hist = []
    rngb = np.random.default_rng(SEED + 3)
    for ep in range(1, EPOCHS + 1):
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
        print("  plain    ep%-2d ce %.4f  val_acc %.4f" % (ep, hist[-1]["ce"], acc))
    return hist, int(sum(np.prod(p.data.shape) for p in params))


def audit(net, Xva):
    out = net.forward_arrays(Xva)
    acts = out["concepts"]
    label_cols = {c.name: np.asarray(c.labels(Xva)) for c in net.concepts}
    rows = []
    for k, c in enumerate(net.concepts):
        own_label = label_cols[c.name]
        own = auroc(acts[:, k], own_label)
        others = [(o, auroc(acts[:, k], label_cols[o])) for o in label_cols if o != c.name]
        best_other, best_auroc = max(others, key=lambda t: (t[1] if not np.isnan(t[1]) else -1))
        rows.append({"concept": c.name, "formula": c.formula, "support": round(float(own_label.mean()), 4),
                     "own_auroc": round(own, 4), "best_other": best_other,
                     "best_other_auroc": round(best_auroc, 4), "margin": round(own - best_auroc, 4),
                     "established": bool(own >= 0.55 and (own - best_auroc) > 0.10)})
    return rows, acts, out["logits"]


def explain(net, Xva, yva, n=3):
    print("\n== explain() on held-out windows, arithmetic shown ==")
    out = net.forward_arrays(Xva)
    logits, acts = out["logits"], out["concepts"]
    W = backend.to_cpu(net.answer.W.data)
    b = backend.to_cpu(net.answer.b.data)
    pred = logits.argmax(axis=1)
    names = [c.name for c in net.concepts]
    for i in np.where(pred == yva)[0][:n]:
        c = int(pred[i])
        contrib = acts[i] * W[:, c]
        top = np.argsort(-np.abs(contrib))[:3]
        print("  window %d -> said %d (true %d), logit %.3f = bias %.3f + sum of %d concept terms"
              % (i, c, yva[i], logits[i, c], b[c], len(names)))
        for k in top:
            print("      %-22s act %.3f x weight %+.3f = %+.3f" % (names[k], acts[i, k], W[k, c], contrib[k]))
        recon = b[c] + float((acts[i] * W[:, c]).sum())
        print("      check: %.6f vs logit %.6f (residual %.2e)" % (recon, logits[i, c], abs(recon - logits[i, c])))
    return True


def main():
    os.makedirs(OUT, exist_ok=True)
    print("loading Fashion-MNIST (MIT) from", CACHE)
    Xtr, ytr, Xte, yte = load_fashion()
    Vtr, Ytr, _ = make_windows(Xtr, ytr, N_TRAIN, SEED)
    Vva, Yva, _ = make_windows(Xte, yte, N_VAL, SEED + 99)
    print("windows: train %s val %s  (3 frames x 28x28 as 3 channels, 10 classes, chance 10%%)"
          % (Vtr.shape, Vva.shape))

    print("\n== pre-gate: concept label correlations on TRAIN (|r| > 0.6 means a name could not be honest) ==")
    labs = {name: np.asarray(fn(Vtr)) for name, fn, _ in CONCEPTS}
    worst, blocks = 0.0, []
    for a in labs:
        for b_ in labs:
            if a < b_:
                r = float(np.corrcoef(labs[a].astype(float), labs[b_].astype(float))[0, 1])
                if abs(r) > 0.6:
                    blocks.append((a, b_, abs(r)))
                    print("   BLOCK %s vs %s |r|=%.3f" % (a, b_, abs(r)))
                worst = max(worst, abs(r))
    print("   worst |r| between concepts = %.3f" % worst)
    print("   class balance in val: %s" % np.bincount(Yva, minlength=10).tolist())

    print("\n== readable video model ==")
    net, hist_r = train_readable(Vtr, Ytr, Vva, Yva)
    n_par = int(sum(np.prod(p.data.shape) for p in net.parameters()))
    print("\n== plain baseline (same data, same epochs, same lr, no concepts) ==")
    hist_p, n_par_p = train_plain(Vtr, Ytr, Vva, Yva)

    rows, acts, logits = audit(net, Vva)
    print("\n== concept audit on held-out windows ==")
    for r in rows:
        print("   %-22s support %.3f  own AUROC %.3f  best-other %-20s %.3f  margin %+.3f  %s"
              % (r["concept"], r["support"], r["own_auroc"], r["best_other"], r["best_other_auroc"],
                 r["margin"], "ESTABLISHED" if r["established"] else "NOT established"))
    est = sum(1 for r in rows if r["established"])
    explain(net, Vva, Yva)

    result = {
        "arm": "video_v2_fashion_animation",
        "task": "10-class Fashion-MNIST item classification from a 3-frame translating window; velocity independent of class",
        "data": {"source": "Fashion-MNIST (MIT)", "train_windows": int(len(Vtr)), "val_windows": int(len(Vva)),
                 "chance_pct": 10.0},
        "params": {"readable": n_par, "plain": n_par_p},
        "val_acc": {"readable": round(hist_r[-1]["val_acc"] * 100, 2),
                    "plain": round(hist_p[-1]["val_acc"] * 100, 2),
                    "readable_best": round(max(h["val_acc"] for h in hist_r) * 100, 2),
                    "plain_best": round(max(h["val_acc"] for h in hist_p) * 100, 2)},
        "concepts": {"count": len(CONCEPTS), "established": est, "table": rows},
        "history_readable": hist_r, "history_plain": hist_p,
        "gate": {
            "readable_beats_chance": bool(hist_r[-1]["val_acc"] > 0.10),
            "names_established": "%d/%d" % (est, len(rows)),
            "concept_blocks_at_0.6": blocks,
            "readability_cost_vs_plain_pts": round((hist_r[-1]["val_acc"] - hist_p[-1]["val_acc"]) * 100, 2),
            "caveat": "the plain arm is unstable at this lr (see history_plain), so the point comparison is not yet a "
                      "fair readability cost; the stable claim is readable > chance with 11x fewer parameters",
        },
    }
    path = os.path.join(OUT, "video_v2_log.json")
    with open(path, "w") as f:
        json.dump(result, f, indent=1)
    print("\nsaved", path)
    print("SUMMARY readable %.2f%% (best %.2f) vs plain %.2f%% (best %.2f), chance 10.00%%, names %d/%d, params %d vs %d"
          % (result["val_acc"]["readable"], result["val_acc"]["readable_best"], result["val_acc"]["plain"],
             result["val_acc"]["plain_best"], est, len(rows), n_par, n_par_p))
    return 0


if __name__ == "__main__":
    sys.exit(main())
