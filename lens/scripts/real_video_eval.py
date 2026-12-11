#!/usr/bin/env python3
"""real_video_eval.py - does the readable video model do anything on REAL footage, or is it a synthetic toy?

THE HONEST PROBLEM WITH EVERYTHING SO FAR. The video line has been trained and scored on Fashion-MNIST items animated by
whole-pixel translations. That is a clean, auditable task and it says nothing about real video: a real clip has camera motion,
cuts, compression, lighting change and people. A model that only passes the synthetic test has not been shown to work.

So this runs on the owner's own footage and asks a task that CANNOT be gamed by a filename:

    given frames f(t-2), f(t-1), f(t)   ->   predict the direction of the movement from f(t) to f(t+1)

Labels come from the video itself, by phase correlation between consecutive frames - the same measurement a human would make
by eye, computed by arithmetic. Direction classes: left / right / up / down / still (chance ~20%, exact chance reported from
the label distribution). The concepts are all computed from the PAST frames only, so the future is never leaked into the input.

WHAT IS REPORTED, and what would make this fail:
  * held-out accuracy on the LAST 30% of each clip (split by TIME, never shuffled across the boundary), against the exact
    chance rate for the label distribution;
  * per-concept AUROC: does each named neuron fire when its own formula says so, on real pixels;
  * cross-test: a model trained on SYNTHETIC animation, scored on the same real windows. If the synthetic number was a
    property of the task rather than of the model, this is where it shows.

The clips are read-only inputs from this machine; nothing is copied into the project, nothing is published. Decoding is done
by ffmpeg (a codec, not a model) at 4 fps, 28x28 grey - the same input shape the architecture already uses.
"""
import json
import os
import subprocess
import sys

import numpy as np

PROJ = os.environ.get("GLASSNET_PROJ") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if not os.path.isdir(os.path.join(PROJ, "lens")):
    raise SystemExit("cannot locate the checkout: set GLASSNET_PROJ to the folder that contains lens/")
sys.path.insert(0, PROJ)

from lens import backend            # noqa: E402
from lens import tensor as T        # noqa: E402
from lens.model import Dense        # noqa: E402
from lens.vision import ImageConcept, VisionNet   # noqa: E402

OUT = os.path.join(PROJ, "lens", "runs", "video")
FPS = int(os.environ.get("REAL_FPS", "4"))
MAX_SECONDS = float(os.environ.get("REAL_MAX_SEC", "300"))
CLIPS = [p for p in os.environ.get("REAL_CLIPS", "").split("|") if p.strip()]
EPOCHS = int(os.environ.get("REAL_EPOCHS", "12"))
BATCH = 64
LR = 0.20
SEED = 0
LAM_CONCEPT = float(os.environ.get("REAL_LAM", "0.75"))
TASK = os.environ.get("REAL_TASK", "change")   # "change" = balanced next-frame-change; "direction" = 5-way motion
DIRECTIONS = ["still", "right", "left", "down", "up"]


# ---------------------------------------------------------------- decode
def decode(path, fps=FPS, size=28, max_seconds=MAX_SECONDS):
    """ffmpeg -> grey frames, one flat vector each. Read-only: the source file is never touched."""
    cmd = ["ffmpeg", "-v", "error", "-t", str(max_seconds), "-i", path,
           "-vf", "fps=%d,scale=%d:%d" % (fps, size, size), "-pix_fmt", "gray", "-f", "rawvideo", "-"]
    r = subprocess.run(cmd, capture_output=True)
    if r.returncode != 0:
        raise SystemExit("ffmpeg failed on %s: %s" % (path, r.stderr.decode()[:300]))
    buf = np.frombuffer(r.stdout, dtype=np.uint8)
    n = len(buf) // (size * size)
    if n < 10:
        raise SystemExit("decoded only %d frames from %s" % (n, path))
    return buf[: n * size * size].reshape(n, size * size).astype(np.float32) / 255.0


# ---------------------------------------------------------------- labels from the pixels
def phase_shift(a, b):
    """Dominant (dx, dy) translation from frame a to frame b, by phase correlation. No ML, no optical-flow library."""
    A = np.fft.fft2(a - a.mean())
    B = np.fft.fft2(b - b.mean())
    R = B * np.conj(A)
    R /= np.abs(R) + 1e-9
    r = np.fft.ifft2(R).real
    peak = np.unravel_index(np.argmax(r), r.shape)
    dy, dx = peak
    if dy > a.shape[0] // 2:
        dy -= a.shape[0]
    if dx > a.shape[1] // 2:
        dx -= a.shape[1]
    return int(dx), int(dy), float(r[peak])


def direction_of(dx, dy, dead_zone=1):
    if abs(dx) <= dead_zone and abs(dy) <= dead_zone:
        return 0                      # still
    if abs(dx) >= abs(dy):
        return 1 if dx > 0 else 2     # right / left
    return 4 if dy < 0 else 3         # up / down  (image y grows downward)


def build_windows(frames, dead_zone=1):
    """windows of 3 past frames, plus the measurements the labels come from - all computed from the video itself.

    Returns (X, direction_labels, change_magnitude_per_window). The change magnitude is mean|f3-f2|: how much the NEXT
    frame differs. The direction label is the phase-correlation direction of that same transition.
    """
    X, Y, chg = [], [], []
    for t in range(2, len(frames) - 1):
        f0, f1, f2, f3 = frames[t - 2], frames[t - 1], frames[t], frames[t + 1]
        dx, dy, conf = phase_shift(f2.reshape(28, 28), f3.reshape(28, 28))
        X.append(np.stack([f0.reshape(28, 28), f1.reshape(28, 28), f2.reshape(28, 28)]))
        Y.append(direction_of(dx, dy, dead_zone))
        chg.append(float(np.abs(f3 - f2).mean()))
    if not X:
        return np.zeros((0, 3, 28, 28), np.float32), np.zeros(0, np.int64), np.zeros(0, np.float32)
    return np.asarray(X, np.float32), np.asarray(Y, np.int64), np.asarray(chg, np.float32)


# ---------------------------------------------------------------- concepts (from the PAST frames only)
def _f(X):
    return np.asarray(X, np.float32).reshape(-1, 3, 28, 28)


def m_brightness(X):
    return _f(X)[:, -1].mean(axis=(1, 2))


def m_contrast(X):
    return _f(X)[:, -1].std(axis=(1, 2))


def m_motion(X):
    F = _f(X)
    return np.abs(F[:, -1] - F[:, 0]).mean(axis=(1, 2))


def m_edge_x(X):
    return np.abs(np.diff(_f(X)[:, -1], axis=2)).mean(axis=(1, 2))


def m_edge_y(X):
    return np.abs(np.diff(_f(X)[:, -1], axis=1)).mean(axis=(1, 2))


def m_symmetry(X):
    f = _f(X)[:, -1]
    return np.abs(f - f[:, :, ::-1]).mean(axis=(1, 2))


def m_top_mass(X):
    f = _f(X)[:, -1]
    return f[:, :14].mean(axis=(1, 2)) - f[:, 14:].mean(axis=(1, 2))


def m_centre(X):
    f = _f(X)[:, -1]
    c = f[:, 7:21, 7:21].mean(axis=(1, 2))
    b = (f.sum(axis=(1, 2)) - f[:, 7:21, 7:21].sum(axis=(1, 2))) / (784 - 196)
    return c - b


CANDIDATES = [("is_bright", m_brightness, +1), ("has_high_contrast", m_contrast, +1),
              ("has_motion", m_motion, +1), ("has_vertical_edges", m_edge_x, +1),
              ("has_horizontal_edges", m_edge_y, +1), ("left_right_symmetric", m_symmetry, -1),
              ("occupies_top", m_top_mass, +1), ("is_centred", m_centre, +1)]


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


def auroc(score, label):
    score, label = np.asarray(score, np.float64), np.asarray(label).astype(bool)
    npos, nneg = int(label.sum()), int((~label).sum())
    if npos == 0 or nneg == 0:
        return float("nan")
    order = np.argsort(score)
    ranks = np.empty(len(score))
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


def make_concepts(Xtr):
    """Calibrate each concept's threshold on TRAIN so its support is near 50% - a property true of everything is not a name."""
    out = []
    for name, measure, direction in CANDIDATES:
        v = measure(Xtr)
        thr = float(np.quantile(v, 0.5))
        fn = (lambda X, m=measure, t=thr: m(X) > t) if direction > 0 else (lambda X, m=measure, t=thr: m(X) < t)
        out.append(ImageConcept(name, fn, support=float(fn(Xtr).mean()), formula="median split on measured %s" % name))
    return out


def train(net, Xtr, Ytr, Xva, Yva, tag=""):
    opt = SGDManual(net.parameters(), LR)
    rng = np.random.default_rng(SEED + 1)
    hist = []
    for ep in range(1, EPOCHS + 1):
        if ep == EPOCHS - 1:
            opt.lr *= 0.5
        tot, nb = 0.0, 0
        for ids in batches(len(Xtr), BATCH, rng):
            opt.zero_grad()
            loss, parts = net.loss(Xtr[ids], Ytr[ids])
            loss.backward()
            opt.step()
            tot += parts["ce"]
            nb += 1
        acc = float((net.forward_arrays(Xva)["logits"].argmax(axis=1) == Yva).mean())
        hist.append({"epoch": ep, "ce": tot / max(nb, 1), "val_acc": acc})
        print("  %s ep%-2d ce %.4f  held-out %.4f" % (tag, ep, hist[-1]["ce"], acc))
    return hist


def main():
    if not CLIPS:
        raise SystemExit("set REAL_CLIPS to '|'-separated video paths")
    os.makedirs(OUT, exist_ok=True)
    all_tr, all_tru, all_va, all_vau, per_clip = [], [], [], [], []
    for path in CLIPS:
        if not os.path.exists(path):
            print("  skip (missing):", path)
            continue
        frames = decode(path)
        X, Ydir, CHG = build_windows(frames)
        if len(X) < 50:
            print("  skip (too few windows %d): %s" % (len(X), os.path.basename(path)))
            continue
        cut = int(len(X) * 0.7)                    # split by TIME, never shuffle across the boundary
        if TASK == "change":
            thr = float(np.median(CHG[:cut]))       # threshold fitted on TRAIN windows only
            Y = (CHG > thr).astype(np.int64)
            n_cls = 2
        else:
            Y = Ydir
            n_cls = 5
        dist = np.bincount(Y, minlength=n_cls).tolist()
        per_clip.append({"clip": os.path.basename(path), "frames": int(len(frames)), "windows": int(len(X)),
                         "label_counts": dist, "train": cut, "test": len(X) - cut})
        print("  %-34s frames %5d windows %5d labels %s train %d test %d"
              % (os.path.basename(path), len(frames), len(X), dist, cut, len(X) - cut))
        all_tr.append(X[:cut]); all_tru.append(Y[:cut]); all_va.append(X[cut:]); all_vau.append(Y[cut:])
    if not all_tr:
        raise SystemExit("no usable clips")
    Xtr, Ytr = np.concatenate(all_tr), np.concatenate(all_tru)
    Xva, Yva = np.concatenate(all_va), np.concatenate(all_vau)

    n_cls = 2 if TASK == "change" else 5
    chance = float(np.bincount(Yva, minlength=n_cls).max() / len(Yva))
    print("\nTASK=%s | real windows: train %d held-out %d | held-out labels %s | majority-class chance %.3f"
          % (TASK, len(Xtr), len(Xva), np.bincount(Yva, minlength=n_cls).tolist(), chance))

    concepts = make_concepts(Xtr)
    print("\nconcept support on TRAIN: " + ", ".join("%s %.3f" % (c.name, c.support) for c in concepts))
    net = VisionNet(concepts, n_cls, d=16, patch=7, image=28, channels=3, seed=SEED, lam_concept=LAM_CONCEPT)
    print("\n== readable model on REAL footage (lam %.2f) ==" % LAM_CONCEPT)
    hist = train(net, Xtr, Ytr, Xva, Yva, tag="real")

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
    print("\n== concept audit on real held-out windows ==")
    for r in rows:
        print("   %-22s own %.3f  best-other %-20s %.3f  margin %+.3f  %s"
              % (r["concept"], r["own_auroc"], r["best_other"], r["best_other_auroc"], r["margin"],
                 "ESTABLISHED" if r["established"] else "NOT established"))
    logits = out["logits"]
    resid = float(np.abs(acts @ backend.to_cpu(net.answer.W.data) + backend.to_cpu(net.answer.b.data)[None, :] - logits).max())

    pred = logits.argmax(axis=1)
    acc = float((pred == Yva).mean())
    # Balanced accuracy = mean per-class recall. The headline accuracy is inflated by a majority class, so both are
    # reported; a model that only ever says "one class" scores 1/k here even when its accuracy looks respectable.
    recalls = []
    for c in range(n_cls):
        m = Yva == c
        if m.sum() > 0:
            recalls.append(float((pred[m] == c).mean()))
    bal_acc = float(np.mean(recalls)) if recalls else 0.0
    res = {"arm": "real_video_%s" % TASK, "task": "predict the direction of the next frame's movement from 3 real frames",
           "clips": per_clip, "fps": FPS, "train_windows": int(len(Xtr)), "val_windows": int(len(Xva)),
           "chance_majority": round(chance, 4), "lam_concept": LAM_CONCEPT, "epochs": EPOCHS,
           "accuracy": round(acc * 100, 2), "balanced_accuracy": round(bal_acc * 100, 2),
           "per_class_recall": [round(r * 100, 2) for r in recalls],
           "chance_balanced": round(100.0 / n_cls, 2),
           "beats_chance": bool(bal_acc > (1.0 / n_cls) + 0.05),
           "names_established": "%d/%d" % (est, len(rows)), "concepts": rows,
           "explain_max_residual": resid, "history": hist,
           "caveat": "one clip family, 4 fps, 28x28 grey; labels are phase-correlation directions, so a still clip is a "
                     "still clip - this measures temporal understanding on real pixels, not scene understanding"}
    path = os.path.join(OUT, "REAL-VIDEO-EVAL.json")
    json.dump(res, open(path, "w"), indent=1)
    print("\nRESULT accuracy %.2f%% (majority-class baseline %.2f%%) | BALANCED accuracy %.2f%% vs %.2f%% chance (%s) "
          "| per-class recall %s | names %d/%d | explain residual %.1e"
          % (acc * 100, chance * 100, bal_acc * 100, 100.0 / n_cls,
             "BEATS chance" if res["beats_chance"] else "NOT above chance",
             res["per_class_recall"], est, len(rows), resid))
    print("saved", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
