#!/usr/bin/env python3
"""bench_real_video.py - train on real dataset videos, then benchmark on unseen clips, a second dataset, and the owner's own footage.

THE QUESTION, in the owner's words: take training videos from online datasets, then test on the videos already on this
computer plus another dataset, and benchmark the model once it is trained. So this is a cross-domain benchmark, not a
held-out split of one corpus:

  TRAIN   first 200 FineGym clips   (CC BY 4.0, real gymnasts, 1280x720)
  TEST A  last 40 FineGym clips     unseen clips, SAME dataset and domain   -> in-domain generalisation
  TEST B  3 egocentric clips        different dataset, different camera    -> cross-dataset
  TEST C  4 clips on this computer  the owner's own film, screen recordings and a studio render -> cross-domain, real life

TASK. "Will the next frame change a lot, or a little?" Labels come from the pixels: mean|frame(t+1) - frame(t)| against a
threshold fitted on TRAIN only. Nothing about the future enters the model's input, no filenames are used, and no human labels
are needed - so the benchmark cannot be gamed by provenance.

REPORTED PER TEST SET: accuracy, BALANCED accuracy (mean per-class recall, the number that survives class imbalance), the
per-class recalls, and the same measurements for a NO-LEARNING baseline (always predict the majority class of that test set)
so a reader can see how much of the score is just the prior. Concept faithfulness is measured on TEST A.

RUN: python lens/scripts/bench_real_video.py            (fetch the clips first with fetch_real_video.py)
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
from lens.vision import ImageConcept, VisionNet   # noqa: E402

DATA = os.path.join(PROJ, "data", "video_real")
OUT = os.path.join(PROJ, "lens", "runs", "video")
FPS = int(os.environ.get("BENCH_FPS", "6"))
# A threshold fitted on gymnast footage is an ABSOLUTE change level; the owner's screen recordings have a completely different
# change distribution, so scoring them against the gym threshold measures threshold transfer, not the model. With this on,
# every test set gets its own median, so the label means the same thing everywhere: "more change than is typical here".
PER_DOMAIN_THRESHOLD = os.environ.get("BENCH_PER_DOMAIN_THRESHOLD", "1") not in ("", "0")
# One variable: may each concept neuron read only its own slice of the patch features? Off = the shipped behaviour.
ROUTE = os.environ.get("BENCH_ROUTE", "0") not in ("", "0")
# Decorrelation penalty strength: 0 = off (the shipped behaviour), >0 = push look-alike concepts apart in the loss.
DECOR = float(os.environ.get("BENCH_DECOR", "0"))
# One ReLU between the patch projection and the concept layer. The front-end is otherwise LINEAR, so every concept neuron
# sees a linear function of the pixels and cannot separate concepts whose real formulas overlap - the standing explanation
# for the motion/edge names failing. This flag existed in vision.py but had never been run.
PATCH_RELU = os.environ.get("BENCH_PATCH_RELU", "0") not in ("", "0")
# Second patch projection at a different scale (0 = off = shipped behaviour). One shared 7x7 projection must express
# coarse shading AND fine edge structure with one 49-pixel vocabulary - the standing explanation for has_vertical_edges
# (0.619 conditional AUROC) and has_motion (0.628) failing. patch2 gives fine structure its own projection.
PATCH2 = int(os.environ.get("BENCH_PATCH2", "0"))
PATCH2_D = int(os.environ.get("BENCH_PATCH2_D", "16"))
# TEST_B fix, ONE seed (the owner's call): the pooled test-set median is still an ABSOLUTE change level -
# a clip whose changes are all tiny gets every window labelled "quiet" and a clip of big changes all "busy",
# so the label does not mean the same thing clip to clip. With this on, every CLIP gets its own median, so
# the label is "more change than is typical in THIS clip" everywhere. The model input is unchanged.
PER_CLIP_THRESHOLD = os.environ.get("BENCH_PER_CLIP_THRESHOLD", "0") not in ("", "0")
# The label lesson measured on 2026-12-11: with per-clip labels alone, TEST_A collapsed to 52.62% because
# "more change than this clip's median" is NOT computable from one 3-frame window - the model cannot see clip
# context. So when CLIP_RELATIVE is on, the input gains a 5th plane: the diff plane DIVIDED by that clip's
# own median diff (computed at decode time from pixels, no labels). Then relative change is IN the input and
# the per-clip label is predictable in every domain. channels becomes 5, labels are per-clip everywhere.
CLIP_RELATIVE = os.environ.get("BENCH_CLIP_RELATIVE", "0") not in ("", "0")
EPOCHS = int(os.environ.get("BENCH_EPOCHS", "14"))
BATCH = 64
LR = 0.20
SEED = 0
LAM = float(os.environ.get("BENCH_LAM", "0.75"))
N_TRAIN_CLIPS = int(os.environ.get("BENCH_TRAIN_CLIPS", "200"))
OWN_CLIPS = [p for p in os.environ.get("BENCH_OWN_CLIPS", "").split("|") if p.strip()]


def decode(path, fps=FPS, size=28, max_seconds=180):
    cmd = ["ffmpeg", "-v", "error", "-t", str(max_seconds), "-i", path,
           "-vf", "fps=%d,scale=%d:%d" % (fps, size, size), "-pix_fmt", "gray", "-f", "rawvideo", "-"]
    r = subprocess.run(cmd, capture_output=True)
    if r.returncode != 0 or not r.stdout:
        return None
    buf = np.frombuffer(r.stdout, dtype=np.uint8)
    n = len(buf) // (size * size)
    if n < 5:
        return None
    return buf[: n * size * size].reshape(n, size * size).astype(np.float32) / 255.0


def windows_with_change(frames):
    # MERGED TEMPORAL PLANE (motion probe, arm C, 3/3 seeds): the input is now 4 planes - the 3 raw
    # frames PLUS |frame(t) - frame(t-2)|. The labels below still come from raw pixels only; the
    # plane just gives the front-end a genuinely non-linear motion feature it could not build itself.
    X, chg = [], []
    for t in range(2, len(frames) - 1):
        a, b, c, d = frames[t - 2], frames[t - 1], frames[t], frames[t + 1]
        diff = np.abs(c.reshape(28, 28) - a.reshape(28, 28))
        X.append(np.stack([a.reshape(28, 28), b.reshape(28, 28), c.reshape(28, 28), diff]))
        chg.append(float(np.abs(d - c).mean()))
    if not X:
        return np.zeros((0, 3, 28, 28), np.float32), np.zeros(0, np.float32)
    return np.asarray(X, np.float32), np.asarray(chg, np.float32)


def F3(X):
    """The 3 raw frame planes of a window batch (4 planes, or 5 with the clip-relative plane) -
    concepts are measured on FRAMES only, never on the added planes, so labels and thresholds
    mean the same thing they always did."""
    X = np.asarray(X, np.float32)
    if X.ndim == 2:
        X = X.reshape(-1, X.shape[1] // 784, 28, 28)
    return X[:, :3]


def m_brightness(X):
    return F3(X)[:, -1].mean(axis=(1, 2))


def m_contrast(X):
    return F3(X)[:, -1].std(axis=(1, 2))


def m_motion(X):
    F = F3(X)
    return np.abs(F[:, -1] - F[:, 0]).mean(axis=(1, 2))


def m_edge_x(X):
    return np.abs(np.diff(F3(X)[:, -1], axis=2)).mean(axis=(1, 2))


def m_edge_y(X):
    return np.abs(np.diff(F3(X)[:, -1], axis=1)).mean(axis=(1, 2))


def m_symmetry(X):
    f = F3(X)[:, -1]
    return np.abs(f - f[:, :, ::-1]).mean(axis=(1, 2))


def m_top_mass(X):
    f = F3(X)[:, -1]
    return f[:, :14].mean(axis=(1, 2)) - f[:, 14:].mean(axis=(1, 2))


def m_centre(X):
    f = F3(X)[:, -1]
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


def load_clips(paths, label=""):
    Xs, Cs, used, skipped, spans = [], [], [], 0, []
    for p in paths:
        fr = decode(p)
        if fr is None:
            skipped += 1
            continue
        X, c = windows_with_change(fr)
        if len(X):
            start = sum(len(x) for x in Xs)
            spans.append((start, start + len(X)))
            Xs.append(X)
            Cs.append(c)
            used.append(os.path.basename(p))
    if not Xs:
        return None, None, used, skipped, spans
    return np.concatenate(Xs), np.concatenate(Cs), used, skipped, spans


def add_relative_plane(X, spans):
    """5th input plane = diff / (that clip's own median diff). Uses only pixels of the clip, never labels.

    OFFLINE-CLIP MODE, NOT CAUSAL STREAMING (owner's note, 2026-12-11): the clip median reads frames from the
    WHOLE clip, including future ones. Legitimate for batch benchmarks; a live/streaming system must use a
    causal running median instead, or this plane is label leakage in disguise."""

    X = np.asarray(X, np.float32)
    out = np.empty((len(X), 5, 28, 28), np.float32)
    out[:, :4] = X
    for lo, hi in spans:
        med = float(np.median(X[lo:hi, 3])) or 1e-6
        out[lo:hi, 4] = np.clip(X[lo:hi, 3] / med, 0.0, 8.0)
    return out


def per_clip_labels(C, spans):
    """Labels = more change than THIS clip's own median (per-clip normalisation for cross-domain tests)."""
    C = np.asarray(C, np.float32)
    Y = np.zeros(len(C), dtype=np.int64)
    for lo, hi in spans:
        Y[lo:hi] = (C[lo:hi] > float(np.median(C[lo:hi]))).astype(np.int64)
    return Y


def evaluate(name, net, X, Y, prior_pred=None):
    if X is None or len(X) == 0:
        return {"set": name, "windows": 0, "note": "no decodable windows"}
    pred = net.forward_arrays(X)["logits"].argmax(axis=1)
    acc = float((pred == Y).mean())
    rec = []
    for c in (0, 1):
        m = Y == c
        rec.append(float((pred[m] == c).mean()) if m.sum() else float("nan"))
    bal = float(np.nanmean(rec))
    majority = int(np.bincount(Y, minlength=2).argmax())
    prior_acc = float((Y == majority).mean())
    out = {"set": name, "windows": int(len(X)), "label_counts": np.bincount(Y, minlength=2).tolist(),
           "accuracy": round(acc * 100, 2), "balanced_accuracy": round(bal * 100, 2),
           "per_class_recall": [None if np.isnan(r) else round(r * 100, 2) for r in rec],
           "always_majority_acc": round(prior_acc * 100, 2),
           "beats_prior": bool(bal > 0.55)}
    print("   %-10s windows %5d  acc %5.2f%%  BALANCED %5.2f%%  recall %s  (always-majority would be %5.2f%%)"
          % (name, out["windows"], out["accuracy"], out["balanced_accuracy"], out["per_class_recall"],
             out["always_majority_acc"]))
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    files = sorted(f for f in os.listdir(DATA) if f.startswith("finegym_") and f.endswith(".mp4"))
    if len(files) < 20:
        raise SystemExit("fewer than 20 FineGym clips in %s - run fetch_real_video.py first" % DATA)
    train_files = files[:N_TRAIN_CLIPS]
    test_files = files[N_TRAIN_CLIPS:]
    ego = sorted(f for f in os.listdir(DATA) if f.startswith("egocentric_"))
    print("train clips %d | same-dataset test clips %d | second-dataset clips %d | own clips %d"
          % (len(train_files), len(test_files), len(ego), len(OWN_CLIPS)))

    Xtr, Ctr, used_tr, skip_tr, tr_spans = load_clips([os.path.join(DATA, f) for f in train_files])
    if Xtr is None:
        raise SystemExit("no training windows decoded")
    if CLIP_RELATIVE:
        # task v2 (clip-relative): the 5th input plane carries diff/clip-median-diff, and the LABEL is
        # clip-relative too - otherwise the plane would sit unused and the label would stay unpredictable.
        Xtr = add_relative_plane(Xtr, tr_spans)
        Ytr = per_clip_labels(Ctr, tr_spans)
    else:
        thr = float(np.median(Ctr))                      # threshold fitted on TRAIN only
        Ytr = (Ctr > thr).astype(np.int64)
    print("train windows %d from %d clips (%d skipped) | %s | label balance %s"
          % (len(Xtr), len(used_tr), skip_tr,
             ("clip-relative labels (median of each clip)" if CLIP_RELATIVE else "change-threshold %.5f" % thr),
             np.bincount(Ytr, minlength=2).tolist()))

    concepts = []
    for name, measure, direction in CANDIDATES:
        v = measure(Xtr)
        t = float(np.quantile(v, 0.5))
        fn = (lambda X, m=measure, tt=t: m(X) > tt) if direction > 0 else (lambda X, m=measure, tt=t: m(X) < tt)
        sup = float(fn(Xtr).mean())
        concepts.append(ImageConcept(name, fn, support=sup, formula="median split on measured %s" % name))
    net = VisionNet(concepts, 2, d=16, patch=7, image=28, channels=5 if CLIP_RELATIVE else 4, seed=SEED, lam_concept=LAM,
                    route_concepts=ROUTE, lam_decor=DECOR, patch_relu=PATCH_RELU,
                    patch2=PATCH2, d2=PATCH2_D)
    opt = SGDManual(net.parameters(), LR)
    rng = np.random.default_rng(SEED + 1)
    print("\n== training the readable video model on real footage (%d windows, %d epochs, lam %.2f) =="
          % (len(Xtr), EPOCHS, LAM))
    for ep in range(1, EPOCHS + 1):
        if ep == EPOCHS - 1:
            opt.lr *= 0.5
        tot, nb = 0.0, 0
        for ids in batches(len(Xtr), BATCH, rng):
            opt.zero_grad()
            loss, parts = net.loss(Xtr[ids], Ytr[ids])
            loss.backward()
            opt.step()
            net.enforce_routing()          # keeps the routing real after every update; a no-op when routing is off
            tot += parts["ce"]
            nb += 1
        if ep % 4 == 0 or ep == EPOCHS:
            print("  ep%-2d ce %.4f" % (ep, tot / max(nb, 1)))

    print("\n== benchmark (balanced accuracy is the number that counts) ==")
    results = []
    for name, paths in (("TEST_A_same_dataset", [os.path.join(DATA, f) for f in test_files]),
                        ("TEST_B_other_dataset", [os.path.join(DATA, f) for f in ego]),
                        ("TEST_C_own_videos", OWN_CLIPS)):
        if not paths:
            continue
        X, C, used, skipped, spans = load_clips(paths)
        if X is None:
            results.append({"set": name, "windows": 0, "note": "no decodable windows"})
            continue
        if CLIP_RELATIVE:
            # task v2 everywhere: the model was trained on the relative plane, so tests get it too and
            # their labels are clip-relative - the label is computable from the input in every domain.
            X = add_relative_plane(X, spans)
            Y = per_clip_labels(C, spans)
            t_use = None
            thr_source = "per-clip median (input carries diff/clip-median-diff)"
        elif PER_CLIP_THRESHOLD:
            Y = per_clip_labels(C, spans)
            t_use = None
            thr_source = "per-clip median (cross-domain normalisation)"
        else:
            t_use = float(np.median(C)) if PER_DOMAIN_THRESHOLD else thr
            Y = (C > t_use).astype(np.int64)
            thr_source = "own-domain median" if PER_DOMAIN_THRESHOLD else "train corpus"
        r = evaluate(name, net, X, Y)
        r["threshold_used"] = t_use
        r["threshold_source"] = thr_source
        r["clips"] = [os.path.basename(p) for p in used][:8]
        r["clips_used"] = len(used)
        r["clips_skipped"] = skipped
        results.append(r)

    # concept faithfulness on the in-domain test set
    Xa, Ca, _, _, spans_a = load_clips([os.path.join(DATA, f) for f in test_files])
    if Xa is not None and CLIP_RELATIVE:
        Xa = add_relative_plane(Xa, spans_a)          # the model reads 5 planes; the audit must feed the same
    rows = []
    if Xa is not None and len(Xa):
        acts = net.forward_arrays(Xa)["concepts"]
        cols = {c.name: np.asarray(c.labels(Xa)) for c in net.concepts}
        for k, c in enumerate(net.concepts):
            own = auroc(acts[:, k], cols[c.name])
            others = [(o, auroc(acts[:, k], cols[o])) for o in cols if o != c.name]
            bo, bv = max(others, key=lambda t: (t[1] if not np.isnan(t[1]) else -1))
            # CONDITIONAL audit: the plain margin above charges a neuron for being faithful when its own concept truly
            # co-varies with a neighbour's in the DATA (is_bright and has_high_contrast overlap by construction). The fair
            # question is asked inside a stratum: among rows where the neighbour's concept is FALSE, does this neuron still
            # separate its own concept? If yes, it means its name and is not a copy of the neighbour.
            own_c = float("nan")
            m = ~cols[bo].astype(bool)
            if m.sum() > 20 and len(np.unique(cols[c.name][m])) > 1:
                own_c = auroc(acts[m, k], cols[c.name][m])
            # Inside that stratum the neighbour concept is constant, so a "margin over the neighbour" is undefined there
            # (that was my first bug: AUROC against a constant label is NaN, so every concept came out False). The right
            # reading is: does this neuron still separate its own concept at all, and does it lose much by holding the
            # neighbour out? A copy of its neighbour would collapse toward 0.5 in that stratum.
            est_c = bool(not np.isnan(own_c) and own_c >= 0.65 and (own - own_c) <= 0.20)
            rows.append({"concept": c.name, "own_auroc": round(own, 4), "best_other": bo,
                         "best_other_auroc": round(bv, 4), "margin": round(own - bv, 4),
                         "own_auroc_conditional": None if np.isnan(own_c) else round(own_c, 4),
                         "best_other_auroc_conditional": None,
                         "conditional_margin": None if np.isnan(own_c) else round(own - own_c, 4),
                         "stratum_rows": int(m.sum()),
                         "established": bool(own >= 0.55 and (own - bv) > 0.10),
                         "established_conditional": est_c})
    est = sum(1 for r in rows if r["established"])
    est_c = sum(1 for r in rows if r.get("established_conditional"))

    res = {"arm": "real_video_crossdomain_benchmark", "task": "next-frame change (2 classes), labels from pixels",
           "train": {"clips": len(used_tr), "windows": int(len(Xtr)), "label_balance": np.bincount(Ytr, minlength=2).tolist(),
                     "threshold": thr if not CLIP_RELATIVE else None,
                     "label_scheme": "clip-relative median" if CLIP_RELATIVE else "train-corpus threshold"},
           "tests": results, "concepts": rows, "names_established": "%d/%d" % (est, len(rows)) if rows else "n/a",
           "names_established_conditional": "%d/%d" % (est_c, len(rows)) if rows else "n/a",
           "fps": FPS, "epochs": EPOCHS, "lam_concept": LAM, "params": int(sum(np.prod(p.data.shape) for p in net.parameters())),
           "licenses": "FineGym + egocentric sample, both CC BY 4.0, see DATA_LICENSES.md",
           "caveat": "own videos are a small sample (4 clips); TEST_B is 3 clips. Balanced accuracy, not headline accuracy, is "
                     "the comparison; a model with no temporal understanding lands near 50% balanced."}
    res["per_domain_threshold"] = PER_DOMAIN_THRESHOLD
    res["per_clip_threshold"] = PER_CLIP_THRESHOLD
    res["temporal_diff_merged"] = True
    res["route_concepts"] = ROUTE
    res["lam_decor"] = DECOR
    res["patch_relu"] = PATCH_RELU
    res["patch2"] = PATCH2
    res["patch2_d"] = PATCH2_D
    path = os.path.join(OUT, "REAL-VIDEO-BENCHMARK%s%s%s%s%s%s.json"
                        % ("-perdomain" if PER_DOMAIN_THRESHOLD else "", "-routed" if ROUTE else "",
                           "-decor%s" % str(DECOR).replace(".", "p") if DECOR > 0 else "",
                           "-prelu" if PATCH_RELU else "",
                           "-p2_%dd%d" % (PATCH2, PATCH2_D) if PATCH2 > 0 else "",
                           "-cliprel" if CLIP_RELATIVE else ""))
    json.dump(res, open(path, "w"), indent=1)
    print("\nnames established on the unseen same-dataset clips: %s" % res["names_established"])
    print("params:", res["params"], "| saved", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
