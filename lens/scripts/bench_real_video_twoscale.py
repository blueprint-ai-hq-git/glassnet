#!/usr/bin/env python3
"""bench_real_video_twoscale.py - task T3: a SECOND patch projection at a coarser scale, with the controls that make the
answer mean something.

THE ASK ON THE BOARD (WORKSPACE.md): does a second patch projection lift has_vertical_edges above 0.65 conditional AUROC
without dropping TEST_A?

WHAT CHANGES. The shipped video front-end cuts each 28x28 frame into a 4x4 grid of 7x7 patches and maps every patch through
ONE linear projection (16 patches x d=16 = 256 features). The arm under test adds a second projection on the 2x2 grid of
14x14 patches (4 patches x d=16 = 64 features) and concatenates: 320 features into the same named concept layer.
Nothing else changes: same clips, same split, same 8 concepts, same train-median thresholds, same loss, same optimiser,
same 14 epochs, same audit code (imported from bench_real_video.py, not re-typed).

WHY FIVE ARMS AND NOT ONE. A second projection adds FEATURES and PARAMETERS as well as a SCALE, so a win on its own would
not say which of the three did it. The controls separate them:
  fine16     shipped model: 16 patches of 7x7, d=16      256 features    reproduces the published numbers at seed 0
  twoscale   7x7 x d=16  +  14x14 x d=16                 320 features    THE ARM UNDER TEST
  wide20     16 patches of 7x7, d=20, one scale          320 features    same feature count, no second scale
  coarse16    4 patches of 14x14, d=16, one scale         64 features    the coarse scale alone
  wide80     16 patches of 7x7, d=80, one scale         1280 features    more parameters than twoscale, one scale
If twoscale beats fine16 but not wide20, the cause is the feature count and not the scale.

RULES. The published split (first 200 FineGym clips train, last 40 = TEST_A) is not touched. TEST_A is used for the
benchmark only. Five seeds per arm, because one seed is not a result. The bars are fixed in this file before the run and
every verdict is printed next to the values it compares. Nothing already on disk is overwritten.

RUN: python3 lens/scripts/bench_real_video_twoscale.py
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
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from lens import backend            # noqa: E402
from lens import tensor as T        # noqa: E402
from lens.model import Dense        # noqa: E402
from lens.vision import ImageConcept, PatchEmbed, VisionNet   # noqa: E402
import bench_real_video as B        # noqa: E402

ARMS_ALL = ["fine16", "twoscale", "wide20", "coarse16", "wide80"]
ARMS = [a.strip() for a in os.environ.get("TS_ARMS", ",".join(ARMS_ALL)).split(",") if a.strip()]
SEEDS = [int(s) for s in os.environ.get("TS_SEEDS", "0,1,2,3,4").split(",")]
TAG = os.environ.get("TS_TAG", "")
OUT_JSON = os.path.join(B.OUT, "REAL-VIDEO-TWOSCALE-SEEDS%s.json" % (("_" + TAG) if TAG else ""))
TARGET = "has_vertical_edges"
BAR_NAME = 0.65        # the ASK: conditional AUROC of has_vertical_edges
BAR_ACC = 1.0          # points of balanced TEST_A accuracy the arm may cost
BAR_SEEDS = max(1, int(np.ceil(0.8 * len(SEEDS))))
PRELU = os.environ.get("TS_PRELU", "0") not in ("", "0")   # one more switch: the one-ReLU front-end of FRONTEND-RELU.md, for a seed-matched control


class TwoScaleVisionNet(VisionNet):
    """VisionNet with a SECOND patch projection at a coarser scale.

    The parent builds the fine front-end (self.front) exactly as shipped. This adds self.front2 on patch2 x patch2
    patches and rebuilds the concept layer to read both feature blocks. The loss, the concept targets, the answer layer
    and the audit are inherited untouched.
    """

    def __init__(self, concepts, n_classes, d=16, patch=7, patch2=14, image=28, channels=3, seed=0, lam_concept=0.75,
                 patch_relu=False):
        VisionNet.__init__(self, concepts, n_classes, d=d, patch=patch, image=image, channels=channels,
                           seed=seed, lam_concept=lam_concept, patch_relu=patch_relu)
        rng = np.random.default_rng(seed + 10007)
        self.patch2 = int(patch2)
        self.front2 = PatchEmbed(patch=patch2, d=d, rng=rng, image=image, channels=channels)
        self.P2 = self.front2.P
        self.concept = Dense((self.P + self.P2) * self.D, self.K, rng, name="concept")

    def forward(self, images):
        x = T.concat([self.front(images), self.front2(images)], axis=1)
        if self.patch_relu:
            x = T.relu(x)
        h = T.sigmoid(self.concept(x))
        return {"concepts": h, "logits": self.answer(h)}

    def parameters(self):
        return (self.front.parameters() + self.front2.parameters()
                + self.concept.parameters() + self.answer.parameters())


def build(arm, concepts, seed):
    common = dict(patch=7, image=28, channels=3, seed=seed, lam_concept=B.LAM, patch_relu=PRELU)
    if arm == "fine16":
        return VisionNet(concepts, 2, d=16, **common)
    if arm == "twoscale":
        return TwoScaleVisionNet(concepts, 2, d=16, patch2=14, **common)
    if arm == "wide20":
        return VisionNet(concepts, 2, d=20, **common)
    if arm == "coarse16":
        common["patch"] = 14
        return VisionNet(concepts, 2, d=16, **common)
    if arm == "wide80":
        return VisionNet(concepts, 2, d=80, **common)
    raise SystemExit("unknown arm: " + arm)


def gradcheck(net, X, y, n_per=20, eps=1e-6, seed=0):
    """Same convention as probe/reasoning_chain_seeds.py: float64, central differences on a sample of weights of EVERY
    parameter tensor, error = max|analytic - numeric| / max|numeric| over that tensor.
    Returns (worst error, name of the worst tensor, dtype the loss was computed in)."""
    rng = np.random.default_rng(seed)
    T.set_dtype("float64")
    try:
        for p in net.parameters():
            p.data = backend.to_dev(np.asarray(backend.to_cpu(p.data), np.float64))
        X64 = np.asarray(X, np.float64)
        total, _parts = net.loss(X64, y)
        dt = str(np.asarray(backend.to_cpu(total.data)).dtype)
        total.backward()
        worst, worst_name = float("nan"), ""
        for p in net.parameters():
            if p.grad is None:
                continue
            ana = np.asarray(backend.to_cpu(p.grad), np.float64).copy()
            base = np.asarray(backend.to_cpu(p.data), np.float64).copy()
            pick = rng.choice(base.size, size=min(n_per, base.size), replace=False)
            idxs = [np.unravel_index(int(i), base.shape) for i in pick]
            num = np.zeros(len(idxs))
            for j, idx in enumerate(idxs):
                o = base[idx]
                p.data[idx] = o + eps
                lp = float(backend.to_cpu(net.loss(X64, y)[0].data))
                p.data[idx] = o - eps
                lm = float(backend.to_cpu(net.loss(X64, y)[0].data))
                p.data[idx] = o
                num[j] = (lp - lm) / (2.0 * eps)
            sel = tuple(zip(*idxs))
            err = float(np.abs(ana[sel] - num).max()) / max(float(np.abs(num).max()), 1e-12)
            if not (err < worst):
                worst, worst_name = err, p.name
        return worst, worst_name, dt
    finally:
        T.set_dtype("float32")


def train(net, Xtr, Ytr, seed):
    """The shipped training loop, step for step, with the seed as its only free argument."""
    opt = B.SGDManual(net.parameters(), B.LR)
    rng = np.random.default_rng(seed + 1)
    hist = []
    for ep in range(1, B.EPOCHS + 1):
        if ep == B.EPOCHS - 1:
            opt.lr *= 0.5
        tot, nb = 0.0, 0
        for ids in B.batches(len(Xtr), B.BATCH, rng):
            opt.zero_grad()
            loss, parts = net.loss(Xtr[ids], Ytr[ids])
            loss.backward()
            opt.step()
            net.enforce_routing()
            tot += parts["ce"]
            nb += 1
        hist.append({"epoch": ep, "ce": tot / max(nb, 1)})
    return hist


def boot_ci(score, label, n=1000, seed=0):
    """95% interval over TEST SAMPLING only: resample the stratum rows with replacement and recompute the AUROC."""
    rng = np.random.default_rng(seed)
    score, label = np.asarray(score, np.float64), np.asarray(label).astype(bool)
    vals = []
    for _ in range(n):
        idx = rng.integers(0, len(score), len(score))
        if label[idx].all() or (~label[idx]).all():
            continue
        vals.append(B.auroc(score[idx], label[idx]))
    if len(vals) < n // 2:
        return (float("nan"), float("nan"))
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)))


def audit(net, Xa):
    """The shipped audit (own AUROC, best other name, CONDITIONAL AUROC inside the stratum where that other name is
    false), field for field, plus one extra column in a FIXED stratum: rows where has_high_contrast is false."""
    acts = net.forward_arrays(Xa)["concepts"]
    cols = {c.name: np.asarray(c.labels(Xa)) for c in net.concepts}
    hc_false = ~cols["has_high_contrast"].astype(bool)
    rows = []
    for k, c in enumerate(net.concepts):
        own = B.auroc(acts[:, k], cols[c.name])
        others = [(o, B.auroc(acts[:, k], cols[o])) for o in cols if o != c.name]
        bo, bv = max(others, key=lambda t: (t[1] if not np.isnan(t[1]) else -1))
        m = ~cols[bo].astype(bool)
        own_c = float("nan")
        if m.sum() > 20 and len(np.unique(cols[c.name][m])) > 1:
            own_c = B.auroc(acts[m, k], cols[c.name][m])
        est_c = bool(not np.isnan(own_c) and own_c >= 0.65 and (own - own_c) <= 0.20)
        own_hc = float("nan")
        if hc_false.sum() > 20 and len(np.unique(cols[c.name][hc_false])) > 1:
            own_hc = B.auroc(acts[hc_false, k], cols[c.name][hc_false])
        ci = None
        if c.name == TARGET and not np.isnan(own_c):
            lo, hi = boot_ci(acts[m, k], cols[c.name][m])
            ci = [round(lo, 4), round(hi, 4)]
        rows.append({"concept": c.name, "support_test": round(float(cols[c.name].mean()), 4),
                     "own_auroc": round(own, 4), "best_other": bo, "best_other_auroc": round(bv, 4),
                     "margin": round(own - bv, 4), "stratum_rows": int(m.sum()),
                     "own_auroc_conditional": None if np.isnan(own_c) else round(own_c, 4),
                     "cond_boot95": ci,
                     "established": bool(own >= 0.55 and (own - bv) > 0.10),
                     "established_conditional": est_c,
                     "own_auroc_has_high_contrast_false": None if np.isnan(own_hc) else round(own_hc, 4),
                     "stratum2_rows": int(hc_false.sum())})
    return rows


def val(run, name, key="own_auroc_conditional"):
    row = [c for c in run["concepts"] if c["concept"] == name][0]
    v = row.get(key)
    return float(v) if v is not None else float("nan")


def verdict(ok, text):
    return ("PASS " if ok else "FAIL ") + text


def main():
    if os.path.exists(OUT_JSON):
        raise SystemExit("refusing to overwrite an existing result: " + OUT_JSON)
    os.makedirs(B.OUT, exist_ok=True)
    files = sorted(f for f in os.listdir(B.DATA) if f.startswith("finegym_") and f.endswith(".mp4"))
    train_files = files[:B.N_TRAIN_CLIPS]
    test_files = files[B.N_TRAIN_CLIPS:]
    t0 = time.time()
    Xtr, Ctr, used_tr, skip_tr = B.load_clips([os.path.join(B.DATA, f) for f in train_files])
    if Xtr is None:
        raise SystemExit("no training windows decoded")
    thr = float(np.median(Ctr))
    Ytr = (Ctr > thr).astype(np.int64)
    Xa, Ca, used_a, skip_a = B.load_clips([os.path.join(B.DATA, f) for f in test_files])
    if Xa is None:
        raise SystemExit("no TEST_A windows decoded")
    t_a = float(np.median(Ca)) if B.PER_DOMAIN_THRESHOLD else thr
    Ya = (Ca > t_a).astype(np.int64)
    print("decoded in %.1fs | train windows %d from %d clips (%d skipped) | TEST_A windows %d from %d clips (%d skipped)"
          % (time.time() - t0, len(Xtr), len(used_tr), skip_tr, len(Xa), len(used_a), skip_a))
    print("change thresholds: train %.5f | TEST_A uses %s %.5f"
          % (thr, "its own median" if B.PER_DOMAIN_THRESHOLD else "the train", t_a))

    concepts = []
    for name, measure, direction in B.CANDIDATES:
        v = measure(Xtr)
        t = float(np.quantile(v, 0.5))
        fn = (lambda X, m=measure, tt=t: m(X) > tt) if direction > 0 else (lambda X, m=measure, tt=t: m(X) < tt)
        sup = float(fn(Xtr).mean())
        concepts.append(ImageConcept(name, fn, support=sup, formula="median split on measured %s" % name))

    res = {"arm": "real_video_two_scale_projection_seeds",
           "task": "next-frame change (2 classes), labels from pixels - the bench_real_video.py benchmark, TEST_A only",
           "arms": ARMS, "seeds": SEEDS, "patch_relu": PRELU, "epochs": B.EPOCHS, "lam_concept": B.LAM, "lr": B.LR, "batch": B.BATCH,
           "train_windows": int(len(Xtr)), "test_a_windows": int(len(Xa)), "train_threshold": thr, "test_a_threshold": t_a,
           "bars": {"G1a_target_conditional_mean_at_least": BAR_NAME, "G1b_test_a_balanced_may_lose_points": BAR_ACC,
                    "G2_paired_positive_seeds_at_least": BAR_SEEDS},
           "gradcheck": {}, "runs": []}

    for arm in ARMS:
        err, name, dt = gradcheck(build(arm, concepts, 0), Xtr[:32], Ytr[:32])
        res["gradcheck"][arm] = {"max_rel_err": None if np.isnan(err) else float(err), "worst_tensor": name,
                                 "loss_dtype": dt, "weights_per_tensor": 20}
        print("gradcheck %-9s max rel err %s on %s (loss dtype %s)" % (arm, res["gradcheck"][arm]["max_rel_err"], name, dt))
    json.dump(res, open(OUT_JSON, "w"), indent=1)

    for arm in ARMS:
        for seed in SEEDS:
            t0 = time.time()
            net = build(arm, concepts, seed)
            n_par = int(sum(np.prod(p.data.shape) for p in net.parameters()))
            hist = train(net, Xtr, Ytr, seed)
            r_a = B.evaluate("%s s%d" % (arm, seed), net, Xa, Ya)
            rows = audit(net, Xa)
            run = {"arm": arm, "seed": seed, "params": n_par,
                   "features_into_concepts": int(np.asarray(backend.to_cpu(net.concept.W.data)).shape[0]),
                   "train_ce_last": round(float(hist[-1]["ce"]), 4),
                   "test_a": {"windows": r_a["windows"], "accuracy": r_a["accuracy"],
                              "balanced_accuracy": r_a["balanced_accuracy"],
                              "per_class_recall": r_a["per_class_recall"], "label_counts": r_a["label_counts"]},
                   "concepts": rows,
                   "names_plain": "%d/%d" % (sum(1 for r in rows if r["established"]), len(rows)),
                   "names_conditional": "%d/%d" % (sum(1 for r in rows if r["established_conditional"]), len(rows)),
                   "secs": round(time.time() - t0, 1)}
            res["runs"].append(run)
            json.dump(res, open(OUT_JSON, "w"), indent=1)
            os.sync()
            print("%-9s s%d params %6d feats %4d  TEST_A bal %5.2f  %s cond %s boot95 %s  has_motion cond %s  names plain %s cond %s  (%.1fs)"
                  % (arm, seed, n_par, run["features_into_concepts"], r_a["balanced_accuracy"], TARGET,
                     val(run, TARGET), [c for c in rows if c["concept"] == TARGET][0]["cond_boot95"],
                     val(run, "has_motion"), run["names_plain"], run["names_conditional"], run["secs"]))

    summary = {}
    for arm in ARMS:
        rs = [r for r in res["runs"] if r["arm"] == arm]
        if not rs:
            continue
        acc = np.asarray([r["test_a"]["balanced_accuracy"] for r in rs], np.float64)
        tgt = np.asarray([val(r, TARGET) for r in rs], np.float64)
        mot = np.asarray([val(r, "has_motion") for r in rs], np.float64)
        npl = np.asarray([float(r["names_plain"].split("/")[0]) for r in rs], np.float64)
        nco = np.asarray([float(r["names_conditional"].split("/")[0]) for r in rs], np.float64)

        def sd(a):
            return float(np.nanstd(a, ddof=1)) if np.sum(~np.isnan(a)) > 1 else 0.0

        summary[arm] = {"n_seeds": len(rs), "params": rs[0]["params"], "features": rs[0]["features_into_concepts"],
                        "test_a_balanced_mean": round(float(acc.mean()), 2), "test_a_balanced_sd": round(sd(acc), 2),
                        "target_cond_mean": round(float(np.nanmean(tgt)), 4), "target_cond_sd": round(sd(tgt), 4),
                        "motion_cond_mean": round(float(np.nanmean(mot)), 4), "motion_cond_sd": round(sd(mot), 4),
                        "names_plain_mean": round(float(npl.mean()), 2), "names_conditional_mean": round(float(nco.mean()), 2)}

    v = []
    if "twoscale" in summary and "fine16" in summary:
        s, f = summary["twoscale"], summary["fine16"]
        v.append(verdict(bool(s["target_cond_mean"] >= BAR_NAME),
                         "G1a the ASK: has_vertical_edges conditional AUROC, twoscale %.4f (sd %.4f, n=%d) vs bar >= %.2f"
                         % (s["target_cond_mean"], s["target_cond_sd"], s["n_seeds"], BAR_NAME)))
        bar = f["test_a_balanced_mean"] - BAR_ACC
        v.append(verdict(bool(s["test_a_balanced_mean"] >= bar),
                         "G1b TEST_A balanced accuracy, twoscale %.2f (sd %.2f) vs bar >= %.2f (fine16 %.2f minus %.2f)"
                         % (s["test_a_balanced_mean"], s["test_a_balanced_sd"], bar, f["test_a_balanced_mean"], BAR_ACC)))
    for other in ("wide20", "wide80", "coarse16"):
        if "twoscale" in summary and other in summary:
            a = {r["seed"]: val(r, TARGET) for r in res["runs"] if r["arm"] == "twoscale"}
            b = {r["seed"]: val(r, TARGET) for r in res["runs"] if r["arm"] == other}
            common = [s for s in sorted(set(a) & set(b)) if not (np.isnan(a[s]) or np.isnan(b[s]))]
            d = np.asarray([a[s] - b[s] for s in common], np.float64)
            pos = int((d > 0).sum())
            need = min(BAR_SEEDS, len(common))
            ok = bool(len(common) > 0 and d.mean() > 0 and pos >= need)
            label = "G2 scale versus features" if other == "wide20" else "G3 scale versus " + other
            v.append(verdict(ok, "%s: twoscale minus %s on has_vertical_edges conditional = %+.4f, positive in %d of %d "
                           "paired seeds (bar > 0 and >= %d of %d)" % (label, other, float(d.mean()) if len(common) else float("nan"),
                                                                       pos, len(common), need, len(common))))

    res["summary"] = summary
    res["verdicts"] = v
    json.dump(res, open(OUT_JSON, "w"), indent=1)
    os.sync()
    print("\n== per arm: mean over seeds (sd in brackets) ==")
    for arm, s in summary.items():
        print("  %-9s params %6d feats %4d  TEST_A bal %.2f (%.2f)  %s cond %.4f (%.4f)  has_motion cond %.4f (%.4f)  names plain %.1f  cond %.1f"
              % (arm, s["params"], s["features"], s["test_a_balanced_mean"], s["test_a_balanced_sd"], TARGET,
                 s["target_cond_mean"], s["target_cond_sd"], s["motion_cond_mean"], s["motion_cond_sd"],
                 s["names_plain_mean"], s["names_conditional_mean"]))
    print("\n== verdicts (bars fixed before the run) ==")
    for line in v:
        print("  " + line)
    print("\nsaved", OUT_JSON)
    return 0


if __name__ == "__main__":
    sys.exit(main())
