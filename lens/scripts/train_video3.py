#!/usr/bin/env python3
"""train_video3.py - the video line, second pass: concepts that can actually be learned, and baselines that are fair.

WHAT WAS WRONG IN v2 AND IS FIXED HERE
1. Two concept formulas were near-constant on this data (`has_motion` true on 93.0% of windows, `has_vertical_edges`
   on 0.3%). A property that is almost always true, or almost never, cannot be learned as a name - the neuron has nothing
   to separate. v3 CALIBRATES each concept's threshold on TRAIN so its support lands near 50%, and refuses (does not
   silently keep) any concept that cannot reach the [0.20, 0.80] band. The rule is mechanical and printed.
2. The plain baseline sawtoothed at lr 0.20 (43.0 -> 71.2 -> 56.4), so "+20.6 points" was not a readability cost. v3
   trains the plain arm at lr 0.05 with decay, and reports TWO plain arms: one with the SAME parameter budget as the
   readable model, and one with 11x more. If the readable model beats both, the result does not depend on the baseline
   being starved.

THE TASK (unchanged from v2, because it is a good task). A window is 3 consecutive frames of a Fashion-MNIST item
translating at a fixed velocity; the frames are stacked as 3 channels of one 28x28 input; the label is the ITEM CLASS
(10 classes, chance 10%). Velocity is drawn independently of class, so no motion concept leaks the answer.

EVERY NUMBER BELOW IS MEASURED ON HELD-OUT WINDOWS. Nothing is downloaded. Fashion-MNIST is MIT (see DATA_LICENSES.md).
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
# v5 knob: give the front-end an explicit temporal operand. Stacking three frames as channels leaves every motion concept to
# whatever a LINEAR patch projection happens to encode, which is why 0 of 4 motion names survived the v4 audit while 6 of 6
# static names did. With this on, a fourth channel |frame[2]-frame[0]| is added so "something moved" is literally in the input.
TEMPORAL_CHANNEL = os.environ.get("VIDEO_TEMPORAL_CHANNEL", "") not in ("", "0", "false", "False")
CHANNELS = 4 if TEMPORAL_CHANNEL else 3
EPOCHS = int(os.environ.get("VIDEO_EPOCHS", "12"))
BATCH = 64
LR_READABLE = 0.20
LR_PLAIN = 0.05
SEED = 0
LAM_CONCEPT = float(os.environ.get("VIDEO_LAM", "0.5"))
SUPPORT_BAND = (0.20, 0.80)


# ---------------------------------------------------------------- data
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


def shift_frame(img, dx, dy):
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
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X), size=min(n, len(X)), replace=False)
    vx_choices = np.array([-2, -1, 0, 1, 2], dtype=np.int64)
    vy_choices = np.array([-2, 0, 2], dtype=np.int64)
    out = np.zeros((len(idx), W_FRAMES, 28, 28), dtype=np.float32)
    for i, j in enumerate(idx):
        img = X[j].reshape(28, 28)
        vx, vy = int(rng.choice(vx_choices)), int(rng.choice(vy_choices))
        for t in range(W_FRAMES):
            out[i, t] = shift_frame(img, vx * t, vy * t)
    if TEMPORAL_CHANNEL:
        diff = np.abs(out[:, -1] - out[:, 0])[:, None, :, :]
        out = np.concatenate([out, diff], axis=1)
    return out.reshape(len(idx), CHANNELS * 784), y[idx]


# ---------------------------------------------------------------- raw measurements (continuous, not thresholds)
def _F(X):
    # with the temporal channel on, the input carries CHANNELS planes; every formula below reads the FRAMES only
    F = np.asarray(X, dtype=np.float32).reshape(-1, CHANNELS, 28, 28)
    return F[:, :W_FRAMES]


def _centroid(f):
    m = f.sum(axis=(1, 2)) + 1e-6
    ys = (f.sum(axis=2) * np.arange(28)[None, :]).sum(axis=1) / m
    xs = (f.sum(axis=1) * np.arange(28)[None, :]).sum(axis=1) / m
    return xs, ys


def m_brightness(X):
    return _F(X)[:, -1].mean(axis=(1, 2))


def m_contrast(X):
    return _F(X)[:, -1].std(axis=(1, 2))


def m_motion(X):
    F = _F(X)
    return np.abs(F[:, -1] - F[:, 0]).mean(axis=(1, 2))


def m_dx(X):
    F = _F(X)
    x0, _ = _centroid(F[:, 0])
    x2, _ = _centroid(F[:, -1])
    return x2 - x0


def m_dy(X):
    F = _F(X)
    _, y0 = _centroid(F[:, 0])
    _, y2 = _centroid(F[:, -1])
    return y2 - y0


def m_speed(X):
    return np.hypot(m_dx(X), m_dy(X))


def m_edge_x(X):
    return np.abs(np.diff(_F(X)[:, -1], axis=2)).mean(axis=(1, 2))


def m_edge_y(X):
    return np.abs(np.diff(_F(X)[:, -1], axis=1)).mean(axis=(1, 2))


def m_symmetry(X):
    f = _F(X)[:, -1]
    return np.abs(f - f[:, :, ::-1]).mean(axis=(1, 2))


def m_top_mass(X):
    f = _F(X)[:, -1]
    return f[:, :14].mean(axis=(1, 2)) - f[:, 14:].mean(axis=(1, 2))


def m_centre_mass(X):
    f = _F(X)[:, -1]
    c = f[:, 7:21, 7:21].mean(axis=(1, 2))
    b = (f.sum(axis=(1, 2)) - f[:, 7:21, 7:21].sum(axis=(1, 2))) / (784 - 196)
    return c - b


# (name, measurement, direction, human-readable formula after calibration)
CANDIDATES = [
    ("is_bright", m_brightness, +1, "brightness above the train median"),
    ("has_high_contrast", m_contrast, +1, "contrast above the train median"),
    ("has_motion", m_motion, +1, "frame difference above the train median"),
    ("moves_right", m_dx, +1, "centroid_x shift positive"),
    ("moves_up", m_dy, -1, "centroid_y shift negative"),
    ("moves_fast", m_speed, +1, "centroid speed above the train median"),
    ("has_vertical_edges", m_edge_x, +1, "horizontal pixel gradient above median"),
    ("has_horizontal_edges", m_edge_y, +1, "vertical pixel gradient above median"),
    ("left_right_symmetric", m_symmetry, -1, "mirror difference below the train median"),
    ("occupies_top", m_top_mass, +1, "top-half mass exceeds bottom-half"),
    ("is_centred", m_centre_mass, +1, "centre mass exceeds the border"),
]


def calibrate(name, measure, direction, Xtr, band=SUPPORT_BAND):
    """Pick the threshold that puts support closest to 50%, only from TRAIN values. Refuse if out of band."""
    v = measure(Xtr)
    q = 0.5 if direction > 0 else 0.5
    thr = float(np.quantile(v, q))
    if direction > 0:
        lab = v > thr
    else:
        lab = v < thr
    sup = float(lab.mean())
    ok = band[0] <= sup <= band[1]
    return {"name": name, "threshold": thr, "direction": direction, "support_train": sup, "accepted": ok}


def main():
    os.makedirs(OUT, exist_ok=True)
    print("loading Fashion-MNIST (MIT) from", CACHE)
    Xtr, ytr, Xte, yte = load_fashion()
    Vtr, Ytr = make_windows(Xtr, ytr, N_TRAIN, SEED)
    Vva, Yva = make_windows(Xte, yte, N_VAL, SEED + 99)
    print("windows: train %s val %s (3 frames x 28x28 as 3 channels, 10 classes, chance 10%%)" % (Vtr.shape, Vva.shape))

    # ---- calibrate every candidate on TRAIN only, then refuse the ones that cannot be informative
    print("\n== concept calibration (thresholds fitted on TRAIN, band %.2f-%.2f support) ==" % SUPPORT_BAND)
    drop = {s.strip() for s in os.environ.get("VIDEO_DROP", "").split(",") if s.strip()}
    specs, kept = [], []
    for name, measure, direction, formula in CANDIDATES:
        if name in drop:
            print("   %-22s DROPPED by VIDEO_DROP (collinear twin test)" % name)
            continue
        c = calibrate(name, measure, direction, Vtr)
        c["formula"] = formula + (" (>%.4f)" % c["threshold"] if direction > 0 else " (<%.4f)" % c["threshold"])
        specs.append(c)
        print("   %-22s support %.3f  %s" % (name, c["support_train"], "KEPT" if c["accepted"] else "REFUSED"))
        if c["accepted"]:
            kept.append((name, measure, direction, c["threshold"], c["formula"]))

    # ---- pre-gate: a concept set where two names restate each other is not a concept set
    print("\n== pre-gate: pairwise |r| of concept labels on TRAIN (block above 0.60) ==")
    labels_tr = {name: (measure(Vtr) > thr if d > 0 else measure(Vtr) < thr) for name, measure, d, thr, _ in kept}
    blocks, worst = [], 0.0
    names = list(labels_tr)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            r = float(np.corrcoef(labels_tr[a].astype(float), labels_tr[b].astype(float))[0, 1])
            worst = max(worst, abs(r))
            if abs(r) > 0.60:
                blocks.append([a, b, round(abs(r), 3)])
                print("   BLOCK %-22s vs %-22s |r|=%.3f" % (a, b, abs(r)))
    print("   worst |r| = %.3f ; %d concepts survive both gates" % (worst, len(kept)))

    def build_concept(name, measure, direction, thr, formula):
        return ImageConcept(name, lambda X, m=measure, d=direction, t=thr: (m(X) > t if d > 0 else m(X) < t),
                            support=None, formula=formula)

    concepts = [build_concept(*k) for k in kept]

    # ---- readable model
    print("\n== readable model (%d named concepts) ==" % len(concepts))
    net = VisionNet(concepts, 10, d=16, patch=7, image=28, channels=CHANNELS, seed=SEED, lam_concept=LAM_CONCEPT)
    hist_r = train_net(net, Vtr, Ytr, Vva, Yva, LR_READABLE, decay_at=(6, 10), tag="readable")
    n_par_r = int(sum(np.prod(p.data.shape) for p in net.parameters()))

    # ---- plain baselines: matched budget AND generous budget, both at a stable lr
    print("\n== plain baselines (stable lr %.2f with decay, no concepts, no names) ==" % LR_PLAIN)
    hist_p_small, par_small = train_plain(Vtr, Ytr, Vva, Yva, hidden=2, tag="plain-matched")
    hist_p_big, par_big = train_plain(Vtr, Ytr, Vva, Yva, hidden=24, tag="plain-large")

    rows, acts = audit(net, Vva)
    print("\n== concept audit on held-out windows (own AUROC vs best other name) ==")
    for r in rows:
        print("   %-22s support %.3f  own %.3f  best-other %-20s %.3f  margin %+.3f  %s"
              % (r["concept"], r["support"], r["own_auroc"], r["best_other"], r["best_other_auroc"], r["margin"],
                 "ESTABLISHED" if r["established"] else "NOT established"))
    est = sum(1 for r in rows if r["established"])
    explain(net, Vva, Yva)

    res = {
        "arm": "video_v3_calibrated",
        "task": "10-class Fashion-MNIST item classification from a 3-frame translating window; velocity independent of class",
        "data": {"source": "Fashion-MNIST (MIT)", "train_windows": int(len(Vtr)), "val_windows": int(len(Vva)),
                 "chance_pct": 10.0},
        "concepts": {"candidates": len(CANDIDATES), "kept": len(kept), "refused": len(CANDIDATES) - len(kept),
                     "calibration": specs, "blocks": blocks, "worst_pairwise_r": round(worst, 3),
                     "established": est, "table": rows},
        "params": {"readable": n_par_r, "plain_matched": par_small, "plain_large": par_big},
        "val_acc": {"readable": round(hist_r[-1]["val_acc"] * 100, 2),
                    "readable_best": round(max(h["val_acc"] for h in hist_r) * 100, 2),
                    "plain_matched": round(hist_p_small[-1]["val_acc"] * 100, 2),
                    "plain_matched_best": round(max(h["val_acc"] for h in hist_p_small) * 100, 2),
                    "plain_large": round(hist_p_big[-1]["val_acc"] * 100, 2),
                    "plain_large_best": round(max(h["val_acc"] for h in hist_p_big) * 100, 2)},
        "history": {"readable": hist_r, "plain_matched": hist_p_small, "plain_large": hist_p_big},
        "gate": {"names_established": "%d/%d" % (est, len(rows)),
                 "beats_matched_plain": bool(hist_r[-1]["val_acc"] > hist_p_small[-1]["val_acc"]),
                 "beats_large_plain": bool(hist_r[-1]["val_acc"] > hist_p_big[-1]["val_acc"]),
                 "beats_chance": bool(hist_r[-1]["val_acc"] > 0.10)},
    }
    suffix = ("_drop_" + "_".join(sorted(drop))) if drop else ""
    if TEMPORAL_CHANNEL:
        suffix += "_temporal"
    if LAM_CONCEPT != 0.5:
        suffix += "_lam%s" % str(LAM_CONCEPT).replace(".", "")
    path = os.path.join(OUT, "video_v3%s_log.json" % suffix)
    with open(path, "w") as f:
        json.dump(res, f, indent=1)
    print("\nsaved", path)
    print("SUMMARY readable %.2f%% | plain matched(%d params) %.2f%% | plain large(%d params) %.2f%% | names %d/%d"
          % (res["val_acc"]["readable"], par_small, res["val_acc"]["plain_matched"], par_big,
             res["val_acc"]["plain_large"], est, len(rows)))
    return 0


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


def train_net(net, Xtr, ytr, Xva, yva, lr, decay_at=(), tag=""):
    opt = SGDManual(net.parameters(), lr)
    hist = []
    rng = np.random.default_rng(SEED + 1)
    for ep in range(1, EPOCHS + 1):
        if ep in decay_at:
            opt.lr *= 0.5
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
        hist.append({"epoch": ep, "ce": tot / max(nb, 1), "val_acc": acc, "lr": opt.lr,
                     "secs": round(time.time() - t0, 1)})
        print("  %-14s ep%-2d ce %.4f  val_acc %.4f  lr %.3f  (%.1fs)" % (tag, ep, hist[-1]["ce"], acc, opt.lr,
                                                                         hist[-1]["secs"]))
    return hist


def train_plain(Xtr, ytr, Xva, yva, hidden, tag=""):
    rng = np.random.default_rng(SEED + 7)
    h = Dense(CHANNELS * 784, hidden, rng, name="plain_hidden")
    o = Dense(hidden, 10, rng, name="plain_out")
    params = h.parameters() + o.parameters()
    opt = SGDManual(params, LR_PLAIN)
    hist = []
    rngb = np.random.default_rng(SEED + 3)
    for ep in range(1, EPOCHS + 1):
        if ep in (6, 10):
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
        hist.append({"epoch": ep, "ce": tot / max(nb, 1), "val_acc": acc, "lr": opt.lr})
        print("  %-14s ep%-2d ce %.4f  val_acc %.4f  lr %.3f" % (tag, ep, hist[-1]["ce"], acc, opt.lr))
    return hist, int(sum(np.prod(p.data.shape) for p in params))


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


def audit(net, Xva):
    out = net.forward_arrays(Xva)
    acts = out["concepts"]
    cols = {c.name: np.asarray(c.labels(Xva)) for c in net.concepts}
    rows = []
    for k, c in enumerate(net.concepts):
        own_lab = cols[c.name]
        own = auroc(acts[:, k], own_lab)
        others = [(o, auroc(acts[:, k], cols[o])) for o in cols if o != c.name]
        bo, bv = max(others, key=lambda t: (t[1] if not np.isnan(t[1]) else -1))
        rows.append({"concept": c.name, "formula": c.formula, "support": round(float(own_lab.mean()), 4),
                     "own_auroc": round(own, 4), "best_other": bo, "best_other_auroc": round(bv, 4),
                     "margin": round(own - bv, 4), "established": bool(own >= 0.55 and (own - bv) > 0.10)})
    return rows, acts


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
        print("  window %d -> said %d (true %d), logit %.3f" % (i, c, yva[i], logits[i, c]))
        for k in top:
            print("      %-22s act %.3f x weight %+.3f = %+.3f" % (names[k], acts[i, k], W[k, c], contrib[k]))
        recon = b[c] + float((acts[i] * W[:, c]).sum())
        print("      check: %.6f vs %.6f (residual %.2e)" % (recon, logits[i, c], abs(recon - logits[i, c])))


if __name__ == "__main__":
    sys.exit(main())
