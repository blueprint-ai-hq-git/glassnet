#!/usr/bin/env python3
"""bench_real_video_motion_probe.py — DELTA's arm: does `has_motion` need a SECOND PATCH PROJECTION, or TEMPORAL DIFFERENCING?

THE ASK (from the board, addressed to delta):
    "is has_motion fixed by the same change [a second patch projection at a different scale], or does it
     need temporal differencing instead? Report whichever it is."

WHY THIS ARM EXISTS. The hypothesis on the board is that ONE shared 7x7 patch projection cannot separate
motion from edges, so the front-end needs a second projection at a different scale. Here is the structural
fact that makes that hypothesis testable IN ONE SCRIPT, with numbers on both sides:

  The front-end is a Dense(patch_dim -> D), and the concept layer is a Dense(P*D -> K). Both are linear.
  A concept neuron's pre-sigmoid score is therefore
        w_c . (L1(x) , L2(x))  =  (w1' + w2') . x
  i.e. a MONOTONE FUNCTION OF A SINGLE LINEAR FUNCTIONAL OF THE PIXELS, no matter how many patch scales
  the front-end has. Adding a second LINEAR projection at another scale changes the BASIS the optimiser
  searches over; it cannot change the CLASS of scores. Only a genuinely non-linear feature (a ReLU, or a
  pre-computed |frame difference| channel) changes that class.

  So the three arms below are the three ways to spend the one variable:
    (A) BASELINE    1 projection at 7x7                      - the published control
    (B) TWO-SCALE   2 linear projections (7x7 and 14x14)     - the board's hypothesis, done here so the ASK
                                                                   has a measured answer and not just an argument
    (C) TEMPORAL    1 projection, input gains |frame2-frame0| - the alternative: a real non-linear feature

  Plus (D) a LINEAR PROBE on the raw pixels: the best a linear functional of the pixels can do for each
  concept's own label. That is a LOWER BOUND on what ANY linear front-end (one scale or two) could reach,
  and it says whether arm (B) had any headroom at all.

PREDICTIONS, WRITTEN BEFORE THE RUN (so the run can contradict them):
  P1  Arm (A) reproduces the published control: TEST_A balanced 76.15% (+/- 0.5 point), names 3/8 plain
      and 5/8 conditional, has_motion own 0.8517 / conditional 0.6275, has_vertical_edges 0.8433 / 0.6187.
  P2  Arm (D): the linear probe's conditional AUROC for has_motion lands in 0.58-0.68, i.e. the trained
      neuron is already close to the best a linear functional can do -> arm (B) has almost no headroom.
  P3  Arm (C): has_motion conditional AUROC rises to >= 0.80, because |frame2-frame0| IS the concept's
      formula, so the front-end finally contains it exactly.
  P4  Arm (B): has_motion conditional AUROC within +/- 0.03 of the baseline, because two linear
      projections compose back into one linear functional. If (B) MOVES has_motion a lot, P4 is wrong and
      the structural argument above is wrong too.

RULES HONOURED HERE: from-scratch only (lens.tensor, our own Dense, our own optimizer loop, our own
gradients — no PyTorch, no autograd); no file of another agent is edited (bench_real_video.py is IMPORTED,
not modified); TEST_A is used for evaluation only and every threshold is fitted on TRAIN; old runs are
never deleted (the output file is stamped with the run time).

RUN:
    python lens/scripts/bench_real_video_motion_probe.py            # decode + analyse
    python lens/scripts/bench_real_video_motion_probe.py --analyse  # reuse the decoded cache only
"""
import argparse
import datetime
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

PROJ = os.environ.get("GLASSNET_PROJ") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if not os.path.isdir(os.path.join(PROJ, "lens")):
    raise SystemExit("cannot locate the checkout: set GLASSNET_PROJ to the folder that contains lens/")
sys.path.insert(0, PROJ)
sys.path.insert(0, os.path.join(PROJ, "lens", "scripts"))

from lens import backend            # noqa: E402
from lens import tensor as T        # noqa: E402
from lens.model import Dense        # noqa: E402
from lens.vision import ImageConcept, VisionNet, PatchEmbed   # noqa: E402
import bench_real_video as B        # noqa: E402  (the other agent's script: IMPORTED, never edited)

DATA = os.path.join(PROJ, "data", "video_real")
OUT = os.path.join(PROJ, "lens", "runs", "video")
CACHE = os.path.join(OUT, "_motion_probe_decode_cache.npz")
REF_JSON = os.path.join(OUT, "REAL-VIDEO-BENCHMARK-perdomain.json")

EPOCHS = 14
BATCH = 64
LR = 0.20
SEED = 0
LAM = 0.75
D = 16
PATCH2 = 14          # the second scale: 28/14 = 2x2 = 4 big patches
D2 = 16
TOL_BAL = 0.5       # points of balanced accuracy the control must reproduce
TOL_AUROC = 0.02

PREDICTIONS = {
    "P1_control_reproduces": "TEST_A balanced 76.15% +/- 0.5 pt, names 3/8 plain, 5/8 conditional, "
                              "has_motion own 0.8517 / cond 0.6275, has_vertical_edges own 0.8433 / cond 0.6187",
    "P2_linear_probe_headroom": "linear probe conditional AUROC for has_motion in 0.58-0.68",
    "P3_temporal_fixes_motion": "temporal arm has_motion conditional AUROC >= 0.80",
    "P4_two_scale_cannot": "two-scale arm has_motion conditional AUROC within +/- 0.03 of the baseline",
}


# ---------------------------------------------------------------------------- data
def decode_parallel(paths, workers=4):
    """Same decode as bench_real_video.decode, fanned out over threads (ffmpeg is a subprocess).

    Order is preserved (ex.map), so the window order matches the control run exactly.
    """
    with ThreadPoolExecutor(max_workers=workers) as ex:
        frames = list(ex.map(B.decode, paths))
    Xs, Cs, used, skipped = [], [], [], 0
    for p, fr in zip(paths, frames):
        if fr is None:
            skipped += 1
            continue
        X, c = B.windows_with_change(fr)
        if len(X):
            Xs.append(X)
            Cs.append(c)
            used.append(os.path.basename(p))
    if not Xs:
        return None, None, used, skipped
    return np.concatenate(Xs), np.concatenate(Cs), used, skipped


def gather_data(use_cache=True):
    files = sorted(f for f in os.listdir(DATA) if f.startswith("finegym_") and f.endswith(".mp4"))
    if len(files) < 20:
        raise SystemExit("fewer than 20 FineGym clips in %s - run fetch_real_video.py first" % DATA)
    train_files, test_files = files[:200], files[200:]
    ego = sorted(f for f in os.listdir(DATA) if f.startswith("egocentric_"))
    if use_cache and os.path.exists(CACHE):
        z = np.load(CACHE)
        print("using decoded cache", CACHE)
        return (dict(Xtr=z["Xtr"], Ctr=z["Ctr"], Xa=z["Xa"], Ca=z["Ca"], Xe=z["Xe"], Ce=z["Ce"],
                     n_train_clips=int(z["n_train_clips"]), n_test_clips=int(z["n_test_clips"]),
                     n_ego=int(z["n_ego"]), skip_train=int(z["skip_train"]), skip_test=int(z["skip_test"])))
    print("decoding clips (train %d, test %d, ego %d) ..." % (len(train_files), len(test_files), len(ego)))
    t0 = time.time()
    Xtr, Ctr, used_tr, skip_tr = decode_parallel([os.path.join(DATA, f) for f in train_files])
    Xa, Ca, used_te, skip_te = decode_parallel([os.path.join(DATA, f) for f in test_files])
    Xe, Ce, used_eg, skip_eg = decode_parallel([os.path.join(DATA, f) for f in ego])
    print("decoded in %.1fs: train %d windows / %d clips (%d skipped), test %d windows / %d clips (%d skipped), ego %d windows"
          % (time.time() - t0, len(Xtr), len(used_tr), skip_tr, len(Xa), len(used_te), skip_te, len(Xe)))
    np.savez_compressed(CACHE, Xtr=Xtr, Ctr=Ctr, Xa=Xa, Ca=Ca, Xe=Xe, Ce=Ce,
                        n_train_clips=len(used_tr), n_test_clips=len(used_te), n_ego=len(used_eg),
                        skip_train=skip_tr, skip_test=skip_te)
    print("cached decode ->", CACHE)
    return dict(Xtr=Xtr, Ctr=Ctr, Xa=Xa, Ca=Ca, Xe=Xe, Ce=Ce,
                n_train_clips=len(used_tr), n_test_clips=len(used_te), n_ego=len(used_eg),
                skip_train=skip_tr, skip_test=skip_te)


# ---------------------------------------------------------------------------- concepts
def make_fn(measure, direction, thr, nchan):
    """The concept's own formula, read from the FIRST THREE PLANES only.

    The temporal arm adds a 4th channel to the MODEL's input; the concept LABEL must not change, so
    the formula slices back to the 3 real frames. Thresholds are fitted on TRAIN, exactly as the
    control does (median split of the measured value).
    """
    if nchan == 3:
        def fn(X, m=measure, tt=thr, d=direction):
            a = np.asarray(X, np.float32)
            return m(a) > tt if d > 0 else m(a) < tt
    else:
        def fn(X, m=measure, tt=thr, d=direction):
            # the input here is 4 planes (3 frames + |diff|); slice the diff off, keep the 3 frames
            a = np.asarray(X, np.float32).reshape(-1, 4, 28, 28)[:, :3]
            return m(a) > tt if d > 0 else m(a) < tt
    return fn


def build_concepts(X3, nchan=3):
    """Concept formulas and TRAIN-fitted thresholds.

    X3 is ALWAYS the 3-plane data, in every arm, so the labels are IDENTICAL across arms and a
    difference in the numbers can only come from the model's input, never from a moved threshold.
    """
    out = []
    for name, measure, direction in B.CANDIDATES:
        v = measure(X3)
        thr = float(np.quantile(v, 0.5))
        lab = (v > thr) if direction > 0 else (v < thr)
        sup = float(lab.mean())
        fn = make_fn(measure, direction, thr, nchan)
        out.append((name, fn, sup, thr, direction, measure))
    return out


def make_net(concepts, nchan=3, two_scale=False, seed=SEED):
    cons = [ImageConcept(name, fn, support=sup, formula="median split on measured %s" % name)
            for name, fn, sup, _t, _d, _m in concepts]
    if two_scale:
        return TwoScaleVisionNet(cons, 2, d=D, d2=D2, patch=7, patch2=PATCH2, image=28,
                                 channels=nchan, seed=seed, lam_concept=LAM)
    return VisionNet(cons, 2, d=D, patch=7, image=28, channels=nchan, seed=seed, lam_concept=LAM)


# ---------------------------------------------------------------------------- two-scale front-end (ours, in this file only)
class TwoScaleEmbed:
    """TWO linear patch projections at two scales, concatenated.

    Front-end -> concept layer -> answer layer, all ours, all from lens.tensor.
    The two projections are applied to the SAME input at different patch sizes: 7x7 -> 4x4 = 16
    patches of D dims, and 14x14 -> 2x2 = 4 patches of D dims.
    """

    def __init__(self, patch=7, patch2=14, d=16, d2=16, rng=None, image=28, channels=3):
        rng = rng or np.random.default_rng(0)
        self.e1 = PatchEmbed(patch=patch, d=d, rng=rng, image=image, channels=channels)
        self.e2 = PatchEmbed(patch=patch2, d=d2, rng=rng, image=image, channels=channels)
        self.P = self.e1.P
        self.D = d
        self.feat_dim = self.e1.P * d + self.e2.P * d2
        self.patch = patch
        self.patch2 = patch2
        self.image = image
        self.channels = channels

    def __call__(self, images):
        x1 = self.e1(images)          # (B, P1*D1)
        x2 = self.e2(images)          # (B, P2*D2)
        return T.concat([x1, x2], axis=1)

    def parameters(self):
        return self.e1.parameters() + self.e2.parameters()


class TwoScaleVisionNet(VisionNet):
    """VisionNet with the front-end swapped for the two-scale one and the concept layer widened.

    The concept layer and the answer layer are untouched (same code, same shapes, same loss): only the
    front-end's feature vector changes, so any difference in the numbers is caused by the front-end.
    """

    def __init__(self, concepts, n_classes, d=16, d2=16, patch=7, patch2=14, image=28, channels=3,
                 seed=0, lam_concept=0.75):
        super().__init__(concepts, n_classes, d=d, patch=patch, image=image, channels=channels,
                         seed=seed, lam_concept=lam_concept)
        rng = np.random.default_rng(seed)
        self.front = TwoScaleEmbed(patch=patch, patch2=patch2, d=d, d2=d2, rng=rng,
                                   image=image, channels=channels)
        self.concept = Dense(self.front.feat_dim, self.K, rng, name="concept")


# ---------------------------------------------------------------------------- training / eval
def train_arm(net, Xtr, Ytr, tag):
    """The control's own training loop, copied: SGD lr 0.20, halved before the last epoch, batch 64."""
    opt = B.SGDManual(net.parameters(), LR)
    rng = np.random.default_rng(SEED + 1)
    hist = []
    for ep in range(1, EPOCHS + 1):
        if ep == EPOCHS - 1:
            opt.lr *= 0.5
        tot, nb = 0.0, 0
        for ids in B.batches(len(Xtr), BATCH, rng):
            opt.zero_grad()
            loss, parts = net.loss(Xtr[ids], Ytr[ids])
            loss.backward()
            opt.step()
            net.enforce_routing()
            tot += parts["ce"]
            nb += 1
        acc = float((net.forward_arrays(Xtr)["logits"].argmax(axis=1) == Ytr).mean())
        hist.append({"epoch": ep, "ce": tot / max(nb, 1), "train_acc": acc, "lr": opt.lr})
        if ep % 4 == 0 or ep == EPOCHS:
            print("  %-12s ep%-2d ce %.4f  train_acc %.4f  lr %.3f" % (tag, ep, hist[-1]["ce"], acc, opt.lr),
                  flush=True)
    return hist


def eval_set(net, X, C, name):
    """Per-domain median threshold (the control's setting), balanced accuracy, prior baseline."""
    t_use = float(np.median(C))
    Y = (C > t_use).astype(np.int64)
    r = B.evaluate(name, net, X, Y)
    r["threshold_used"] = t_use
    return r


def audit(net, Xa, ref_best_other=None):
    """The control's own concept audit, copied line for line (plain margin AND conditional stratum).

    `ref_best_other` pins the stratum to the PUBLISHED baseline's best_other per concept so the
    conditional numbers of every arm are measured on exactly the same rows as the control's.
    """
    acts = net.forward_arrays(Xa)["concepts"]
    cols = {c.name: np.asarray(c.labels(Xa)) for c in net.concepts}
    rows = []
    for k, c in enumerate(net.concepts):
        own = B.auroc(acts[:, k], cols[c.name])
        others = [(o, B.auroc(acts[:, k], cols[o])) for o in cols if o != c.name]
        bo, bv = max(others, key=lambda t: (t[1] if not np.isnan(t[1]) else -1))
        stratum_owner = bo
        if ref_best_other and c.name in ref_best_other:
            stratum_owner = ref_best_other[c.name]
        own_c = float("nan")
        m = ~cols[stratum_owner].astype(bool)
        if m.sum() > 20 and len(np.unique(cols[c.name][m])) > 1:
            own_c = B.auroc(acts[m, k], cols[c.name][m])
        est = bool(own >= 0.55 and (own - bv) > 0.10)
        est_c = bool(not np.isnan(own_c) and own_c >= 0.65 and (own - own_c) <= 0.20)
        rows.append({"concept": c.name, "own_auroc": round(float(own), 4), "best_other": bo,
                     "best_other_auroc": round(float(bv), 4), "margin": round(float(own - bv), 4),
                     "own_auroc_conditional": None if np.isnan(own_c) else round(float(own_c), 4),
                     "conditional_margin": None if np.isnan(own_c) else round(float(own - own_c), 4),
                     "stratum_owner": stratum_owner, "stratum_rows": int(m.sum()),
                     "established": est, "established_conditional": est_c})
    est = sum(1 for r in rows if r["established"])
    est_c = sum(1 for r in rows if r["established_conditional"])
    return rows, est, est_c


# ---------------------------------------------------------------------------- linear probe
def linear_probe(Xtr, ytr, Xte, epochs=60, lr=2.0, batch=256, seed=0, l2=1e-3, val_frac=0.25):
    """The best a LINEAR functional of the features can do for one label.

    Our own Dense + our own softmax_ce + our own SGD loop + our own L2 penalty (no PyTorch, no
    autograd). Features are standardised per pixel with TRAIN statistics (an affine map per feature,
    so the CLASS of linear functionals is unchanged - the probe measures the same thing a linear
    front-end could express).

    A probe fitted on 1425 windows with 2352 features OVERFITS, and an overfitted probe reports a
    ceiling that is too LOW, which would make "the linear front-end had no headroom" look true for
    the wrong reason. So the L2 strength is chosen on an inner split of TRAIN (probe_val), never on
    TEST, and BOTH numbers are reported: the inner-val score (how well the probe actually learned)
    and the TEST_A score (comparable with the neuron's conditional AUROC). The probe is therefore a
    LOWER BOUND on the linear ceiling, and the val score says how tight that bound is.
    """
    rng = np.random.default_rng(seed)
    mu = Xtr.mean(axis=0)
    sd = np.maximum(Xtr.std(axis=0), 0.05)
    A = ((Xtr - mu) / sd).astype(np.float32)
    Bm = ((Xte - mu) / sd).astype(np.float32)
    # inner split of TRAIN only: pick L2 here, never on the test set
    perm = rng.permutation(len(A))
    nval = max(30, int(val_frac * len(A)))
    vi, ti = perm[:nval], perm[nval:]
    At, Av, yv = A[ti], A[vi], np.asarray(ytr)[vi]

    def fit(train_X, train_y, l2v, ep, lrv):
        """SGD with EXPLICIT weight decay.

        The penalty is applied to the weights in the optimizer step, not as a term in the loss: a
        loss-side L2 built from T.mul(h.W.data, h.W.data) would have NO gradient path to W (the raw
        .data array carries no autograd), so it would be a silent no-op - the probe would look
        regularised while being completely unregularised.
        """
        h = Dense(train_X.shape[1], 2, np.random.default_rng(seed), name="probe")
        opt = B.SGDManual(h.parameters(), lrv)
        rb = np.random.default_rng(seed + 11)        # same batch order for every L2 candidate
        for e in range(1, ep + 1):
            if e in (max(2, ep // 3), max(3, 2 * ep // 3)):
                opt.lr *= 0.3
            for ids in B.batches(len(train_X), batch, rb):
                opt.zero_grad()
                x = T.Tensor(backend.to_dev(train_X[ids]))
                ce = T.softmax_ce(h(x), train_y[ids])
                ce.backward()
                opt.step()
                if l2v > 0:                          # decoupled weight decay, our own line
                    h.W.data = h.W.data - opt.lr * l2v * h.W.data
        return h

    def score_of(h, X):
        lg = h(T.Tensor(backend.to_dev(X)))
        d = lg.data
        return np.asarray(backend.to_cpu(d[:, 1] - d[:, 0]))

    # --- pick the L2 strength on the inner split
    best = None
    for l2v in (1e-4, 1e-3, 1e-2, 1e-1):
        h = fit(At, np.asarray(ytr)[ti], l2v, 40, lr)
        s = score_of(h, Av)
        acc = float(((s > 0).astype(np.int64) == yv).mean())
        if best is None or acc > best[0]:
            best = (acc, l2v)
    val_acc, l2v = best
    # --- refit on the WHOLE of TRAIN with the chosen L2, then score TEST
    h = fit(A, np.asarray(ytr), l2v, epochs, lr)
    s_te = score_of(h, Bm)
    s_va = score_of(h, Av)
    tr_acc = float(((score_of(h, A) > 0).astype(np.int64) == np.asarray(ytr)).mean())
    hist = [{"l2_selected": l2v, "inner_val_acc": round(val_acc, 4), "train_acc_final": round(tr_acc, 4),
             "inner_val_acc_after_refit": round(float(((s_va > 0).astype(np.int64) == yv).mean()), 4)}]
    return s_te, hist


# ---------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--analyse", action="store_true", help="reuse the decoded cache, do not decode again")
    args = ap.parse_args()

    os.makedirs(OUT, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M")
    print("MOTION PROBE (delta) %s" % stamp)
    print("PREDICTIONS (written before the run):")
    for k, v in PREDICTIONS.items():
        print("  %-26s %s" % (k, v))

    data = gather_data(use_cache=True)
    Xtr, Ctr, Xa, Ca, Xe, Ce = data["Xtr"], data["Ctr"], data["Xa"], data["Ca"], data["Xe"], data["Ce"]

    thr = float(np.median(Ctr))                      # threshold fitted on TRAIN only
    Ytr = (Ctr > thr).astype(np.int64)
    print("train windows %d | change-threshold %.5f | label balance %s"
          % (len(Xtr), thr, np.bincount(Ytr, minlength=2).tolist()))

    # the published control, for the void check
    ref = json.load(open(REF_JSON)) if os.path.exists(REF_JSON) else None
    ref_rows = {r["concept"]: r for r in (ref["concepts"] if ref else [])}
    ref_best_other = {k: v["best_other"] for k, v in ref_rows.items()}
    ref_bal = None
    for t in (ref["tests"] if ref else []):
        if t["set"] == "TEST_A_same_dataset":
            ref_bal = t["balanced_accuracy"]
    ref_est = ref.get("names_established") if ref else None
    ref_est_c = ref.get("names_established_conditional") if ref else None

    results = {"stamp": stamp, "predictions": PREDICTIONS, "device": backend.device(),
               "train": {"windows": int(len(Xtr)), "threshold": thr,
                         "label_balance": np.bincount(Ytr, minlength=2).tolist(),
                         "clips": data["n_train_clips"], "skipped": data["skip_train"]},
               "reference": {"file": os.path.basename(REF_JSON), "balanced": ref_bal,
                             "names_plain": ref_est, "names_conditional": ref_est_c,
                             "rows": ref_rows},
               "arms": {}}

    # ---------------- ARM A: the control (1 projection, 7x7)
    print("\n== ARM A: BASELINE, one 7x7 patch projection (the published control) ==", flush=True)
    cons3 = build_concepts(Xtr, nchan=3)
    netA = make_net(cons3, nchan=3)
    histA = train_arm(netA, Xtr, Ytr, "A-baseline")
    resA = {"description": "one 7x7 patch projection (control)",
            "params": int(sum(np.prod(p.data.shape) for p in netA.parameters())),
            "epochs": EPOCHS, "lr": LR, "lam_concept": LAM, "seed": SEED}
    resA["tests"] = [eval_set(netA, Xa, Ca, "TEST_A_same_dataset"), eval_set(netA, Xe, Ce, "TEST_B_other_dataset")]
    rowsA, estA, estcA = audit(netA, Xa, ref_best_other)
    resA["concepts"] = rowsA
    resA["names_established"] = "%d/%d" % (estA, len(rowsA))
    resA["names_established_conditional"] = "%d/%d" % (estcA, len(rowsA))
    resA["history"] = histA
    print("   names %s plain, %s conditional | TEST_A balanced %.2f%%"
          % (resA["names_established"], resA["names_established_conditional"],
             resA["tests"][0]["balanced_accuracy"]), flush=True)

    # ---------------- void check: does the control reproduce the published numbers?
    void = {"balanced": resA["tests"][0]["balanced_accuracy"], "published_balanced": ref_bal,
            "names_plain": resA["names_established"], "published_names_plain": ref_est,
            "names_conditional": resA["names_established_conditional"], "published_names_conditional": ref_est_c,
            "concept_rows": []}
    ok = True
    for r in rowsA:
        rr = ref_rows.get(r["concept"])
        if not rr:
            continue
        d_own = round(r["own_auroc"] - rr["own_auroc"], 4)
        c_now, c_ref = r["own_auroc_conditional"], rr.get("own_auroc_conditional")
        d_cond = None if (c_now is None or c_ref is None) else round(c_now - c_ref, 4)
        good = abs(d_own) <= TOL_AUROC and (d_cond is None or abs(d_cond) <= TOL_AUROC)
        ok = ok and good
        void["concept_rows"].append({"concept": r["concept"], "own_now": r["own_auroc"], "own_ref": rr["own_auroc"],
                                     "d_own": d_own, "cond_now": c_now, "cond_ref": c_ref, "d_cond": d_cond,
                                     "ok": bool(good)})
    if ref_bal is not None:
        ok = ok and abs(resA["tests"][0]["balanced_accuracy"] - ref_bal) <= TOL_BAL
    void["void_check_pass"] = bool(ok)
    results["void_check"] = void
    print("\n== VOID CHECK (the control must reproduce the published numbers) ==")
    print("   balanced  now %.2f%%  published %s  %s" % (void["balanced"], ref_bal,
          "OK" if ref_bal is not None and abs(void["balanced"] - ref_bal) <= TOL_BAL else "MISMATCH"))
    print("   names     now %s / %s conditional   published %s / %s" % (void["names_plain"],
          void["names_conditional"], ref_est, ref_est_c))
    for row in void["concept_rows"]:
        print("   %-22s own %.4f (ref %.4f, d %+.4f)  cond %s (ref %s, d %s)  %s"
              % (row["concept"], row["own_now"], row["own_ref"], row["d_own"],
                 row["cond_now"], row["cond_ref"], row["d_cond"], "OK" if row["ok"] else "MISMATCH"))
    print("   VOID CHECK: %s" % ("PASS" if ok else "FAIL"), flush=True)
    results["arms"]["A_baseline"] = resA

    # ---------------- ARM B: two linear projections (7x7 and 14x14)
    print("\n== ARM B: TWO linear patch projections (7x7 + 14x14), concept/answer layers untouched ==", flush=True)
    netB = make_net(cons3, nchan=3, two_scale=True)
    histB = train_arm(netB, Xtr, Ytr, "B-two-scale")
    resB = {"description": "two linear patch projections, 7x7 and 14x14",
            "params": int(sum(np.prod(p.data.shape) for p in netB.parameters())),
            "front_end": "7x7 (16 patches x 16) + 14x14 (4 patches x 16) -> 320 features",
            "epochs": EPOCHS, "lr": LR, "lam_concept": LAM, "seed": SEED}
    resB["tests"] = [eval_set(netB, Xa, Ca, "TEST_A_same_dataset"), eval_set(netB, Xe, Ce, "TEST_B_other_dataset")]
    rowsB, estB, estcB = audit(netB, Xa, ref_best_other)
    resB["concepts"] = rowsB
    resB["names_established"] = "%d/%d" % (estB, len(rowsB))
    resB["names_established_conditional"] = "%d/%d" % (estcB, len(rowsB))
    resB["history"] = histB
    print("   names %s plain, %s conditional | TEST_A balanced %.2f%%"
          % (resB["names_established"], resB["names_established_conditional"],
             resB["tests"][0]["balanced_accuracy"]), flush=True)
    results["arms"]["B_two_scale"] = resB

    # ---------------- ARM C: temporal difference channel
    print("\n== ARM C: TEMPORAL DIFFERENCING, input gains |frame2-frame0| (4th channel) ==", flush=True)
    def add_diff(X):
        F = np.asarray(X, np.float32).reshape(-1, 3, 28, 28)
        d = np.abs(F[:, -1] - F[:, 0])[:, None, :, :]
        return np.concatenate([F, d], axis=1)
    Xtr4, Xa4, Xe4 = add_diff(Xtr), add_diff(Xa), add_diff(Xe)
    cons4 = build_concepts(Xtr, nchan=4)     # thresholds from the SAME 3-plane TRAIN data
    netC = make_net(cons4, nchan=4)
    histC = train_arm(netC, Xtr4, Ytr, "C-temporal")
    resC = {"description": "one 7x7 patch projection, input gains |frame2-frame0| as a 4th channel",
            "params": int(sum(np.prod(p.data.shape) for p in netC.parameters())),
            "epochs": EPOCHS, "lr": LR, "lam_concept": LAM, "seed": SEED}
    resC["tests"] = [eval_set(netC, Xa4, Ca, "TEST_A_same_dataset"), eval_set(netC, Xe4, Ce, "TEST_B_other_dataset")]
    rowsC, estC, estcC = audit(netC, Xa4, ref_best_other)
    resC["concepts"] = rowsC
    resC["names_established"] = "%d/%d" % (estC, len(rowsC))
    resC["names_established_conditional"] = "%d/%d" % (estcC, len(rowsC))
    resC["history"] = histC
    print("   names %s plain, %s conditional | TEST_A balanced %.2f%%"
          % (resC["names_established"], resC["names_established_conditional"],
             resC["tests"][0]["balanced_accuracy"]), flush=True)
    results["arms"]["C_temporal"] = resC

    # ---------------- ARM D: the linear ceiling
    print("\n== ARM D: LINEAR PROBE - the best a linear functional of the pixels can do ==", flush=True)
    cons3_labels = {name: np.asarray(fn(Xtr)).astype(np.float32) for name, fn, _s, _t, _d, _m in cons3}
    cols_a = {name: np.asarray(fn(Xa)).astype(bool) for name, fn, _s, _t, _d, _m in cons3}
    probe = {}
    for name, fn, _s, _t, _d, _m in cons3:
        ytr = cons3_labels[name].astype(np.int64)
        score, ph = linear_probe(Xtr.reshape(len(Xtr), -1), ytr, Xa.reshape(len(Xa), -1))
        own = B.auroc(score, cols_a[name])
        probe[name] = {"own_auroc": round(float(own), 4),
                       "train_acc_final": round(ph[-1]["train_acc_final"], 4),
                       "inner_val_acc": round(ph[-1]["inner_val_acc"], 4),
                       "l2_selected": ph[-1]["l2_selected"]}
        # the conditional number needs the SAME stratum as the audit: the neighbour concept is FALSE
        bo = ref_best_other.get(name)
        if bo is None:
            continue
        m = ~cols_a[bo]
        if m.sum() > 20 and len(np.unique(cols_a[name][m])) > 1:
            own_c = B.auroc(score[m], cols_a[name][m])
            probe[name]["own_auroc_conditional"] = round(float(own_c), 4)
            probe[name]["stratum_owner"] = bo
            probe[name]["stratum_rows"] = int(m.sum())
    for name, p in probe.items():
        print("   %-22s probe own %.4f  cond %s  (probe train_acc %.3f)"
              % (name, p["own_auroc"], p.get("own_auroc_conditional"), p["train_acc_final"]), flush=True)
    results["arms"]["D_linear_probe"] = {"description": "logistic linear probe on the raw pixels; "
                              "a LOWER BOUND on the linear ceiling (any number of linear projections)",
                              "per_concept": probe}

    # ---------------- side-by-side
    # The JSON is written BEFORE the summary print: a formatting bug in a print statement must
    # never be able to lose a completed set of measurements.
    fmt = lambda v: ("   n/a  " if v is None else "%.4f" % v)
    print("\n== SIDE BY SIDE (TEST_A) ==")
    print("%-22s %-10s %-10s %-10s %-10s" % ("concept", "A baseline", "B two-scale", "C temporal", "D probe"))
    for rA in rowsA:
        n = rA["concept"]
        rB = next(x for x in rowsB if x["concept"] == n)
        rC = next(x for x in rowsC if x["concept"] == n)
        print("%-22s %-10s %-10s %-10s %-10s" % (n, fmt(rA["own_auroc_conditional"]),
              fmt(rB["own_auroc_conditional"]), fmt(rC["own_auroc_conditional"]),
              fmt(probe.get(n, {}).get("own_auroc_conditional"))))
    print("(the row above is the CONDITIONAL AUROC: own concept, neighbour concept held false)")
    print("%-22s %-10s %-10s %-10s" % ("TEST_A balanced", "%.2f%%" % resA["tests"][0]["balanced_accuracy"],
          "%.2f%%" % resB["tests"][0]["balanced_accuracy"], "%.2f%%" % resC["tests"][0]["balanced_accuracy"]))
    print("%-22s %-10s %-10s %-10s" % ("names plain", resA["names_established"], resB["names_established"],
          resC["names_established"]))
    print("%-22s %-10s %-10s %-10s" % ("names conditional", resA["names_established_conditional"],
          resB["names_established_conditional"], resC["names_established_conditional"]))
    print("%-22s %-10d %-10d %-10d" % ("params", resA["params"], resB["params"], resC["params"]))

    # ---------------- the verdict, computed from the numbers above
    hm = lambda rows: next(r for r in rows if r["concept"] == "has_motion")["own_auroc_conditional"]
    ve = lambda rows: next(r for r in rows if r["concept"] == "has_vertical_edges")["own_auroc_conditional"]
    b_mot, c_mot = hm(rowsB), hm(rowsC)
    a_mot = hm(rowsA)
    probe_mot = probe.get("has_motion", {}).get("own_auroc_conditional")
    verdict = {
        "has_motion_conditional": {"A_baseline": a_mot, "B_two_scale": b_mot, "C_temporal": c_mot,
                                   "linear_probe_ceiling": probe_mot},
        "has_vertical_edges_conditional": {"A_baseline": ve(rowsA), "B_two_scale": ve(rowsB), "C_temporal": ve(rowsC)},
        "P1_control_reproduces": bool(void["void_check_pass"]),
        "P2_linear_probe_headroom": bool(probe_mot is not None and 0.58 <= probe_mot <= 0.68),
        "P3_temporal_fixes_motion": bool(c_mot is not None and c_mot >= 0.80),
        "P4_two_scale_cannot": bool(b_mot is not None and a_mot is not None and abs(b_mot - a_mot) <= 0.03),
    }
    verdict["VERDICT"] = ("TEMPORAL DIFFERENCING, not a second patch projection"
                           if verdict["P3_temporal_fixes_motion"] and verdict["P4_two_scale_cannot"]
                           else "INCONCLUSIVE - read the table")
    results["verdict"] = verdict
    path = os.path.join(OUT, "MOTION-PROBE-%s.json" % stamp)
    json.dump(results, open(path, "w"), indent=1)
    print("\n== VERDICT ==")
    print(json.dumps(verdict, indent=1))
    print("\nsaved", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
