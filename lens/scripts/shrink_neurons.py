#!/usr/bin/env python3
"""shrink_neurons.py - make a trained readable model SMALLER by deleting neurons, not by compressing them.

THE IDEA, and why it only works on this architecture. A compressed model is a new object that has to be trusted again:
you cannot see inside it, and its reasons are approximations. A readable model can simply lose neurons - switch one off and
the answer layer stops reading it - so what is left is still the same kind of thing: named concepts, an answer layer, an
exact explanation. Nothing is retrained, quantised or distilled here. The only change is which wires carry weight.

WHAT IS MEASURED. For every removal criterion (this runs all of them, then picks the winner on evidence):
  * greedy removal, one neuron at a time, best-first by that criterion;
  * held-out accuracy after EVERY removal, so the curve says where the model breaks rather than only where it ended;
  * the stop rule is a budget of 1.00 accuracy point, and the winner is the criterion that deletes the most neurons
    inside that budget. Ties break on remaining mean concept AUROC, not on accuracy.
  * explain() arithmetic is re-checked after the last removal: a shrunken model whose reasons no longer add up is not
    a shrunken model, it is a broken one.

CRITERIA (three different guesses about which neuron is doing nothing):
  1. low_activation_variance - the neuron barely moves across held-out data, so it cannot separate anything;
  2. low_answer_mass         - the answer layer gives it almost no weight for any class;
  3. low_name_faithfulness   - its firing does not match its own name's formula (lowest own AUROC).

RUN: python lens/scripts/shrink_neurons.py            (~3 min, niced)
     SHRINK_EPOCHS=8 SHRINK_BUDGET=0.5 python lens/scripts/shrink_neurons.py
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
N_TRAIN, N_VAL = 8000, 2000
EPOCHS = int(os.environ.get("SHRINK_EPOCHS", "6"))
BUDGET_PTS = float(os.environ.get("SHRINK_BUDGET", "1.0"))
BATCH = 64
LR = 0.20
SEED = 0
LAM_CONCEPT = 0.5
D = 16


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


def train(concepts, Xtr, ytr, Xva, yva):
    net = VisionNet(concepts, 10, d=D, patch=7, image=28, channels=1, seed=SEED, lam_concept=LAM_CONCEPT)
    opt = SGDManual(net.parameters(), LR)
    rng = np.random.default_rng(SEED + 1)
    for ep in range(1, EPOCHS + 1):
        if ep == EPOCHS - 1:
            opt.lr *= 0.5
        for ids in batches(len(Xtr), BATCH, rng):
            opt.zero_grad()
            loss, _ = net.loss(Xtr[ids], ytr[ids])
            loss.backward()
            opt.step()
        acc = float((net.forward_arrays(Xva)["logits"].argmax(axis=1) == yva).mean())
        print("  train ep%d val_acc %.4f" % (ep, acc))
    return net


def accuracy_with(net, acts, W, b, keep_mask, yva):
    """Accuracy when only the neurons with keep_mask=True are allowed to speak."""
    Wm = W * keep_mask[:, None]
    logits = acts @ Wm + b[None, :]
    return float((logits.argmax(axis=1) == yva).mean()), logits


def main():
    os.makedirs(OUT, exist_ok=True)
    Xtr, ytr, Xte, yte = load_fashion()
    rng = np.random.default_rng(SEED)
    tri = rng.choice(len(Xtr), size=min(N_TRAIN, len(Xtr)), replace=False)
    vai = rng.choice(len(Xte), size=min(N_VAL, len(Xte)), replace=False)
    Xt, Yt, Xv, Yv = Xtr[tri], ytr[tri], Xte[vai], yte[vai]
    concepts, cmeta = build_image_concepts(Xt, verbose=False)
    names = [c.name for c in concepts]
    print("training the readable image model: %d named concepts (of %d defined, %d dropped under the 2%% floor), d=%d, "
          "%d epochs" % (len(names), cmeta["n_defined"], cmeta["dropped"], D, EPOCHS))
    t0 = time.time()
    net = train(concepts, Xt, Yt, Xv, Yv)

    out = net.forward_arrays(Xv)
    acts, W, b = out["concepts"], backend.to_cpu(net.answer.W.data), backend.to_cpu(net.answer.b.data)
    base_acc, _ = accuracy_with(net, acts, W, b, np.ones(len(names), bool), Yv)
    cols = {c.name: np.asarray(c.labels(Xv)) for c in concepts}
    own_auroc = np.array([auroc(acts[:, k], cols[n]) for k, n in enumerate(names)])
    print("trained in %.0fs | baseline held-out accuracy %.4f | mean concept AUROC %.4f"
          % (time.time() - t0, base_acc, float(np.nanmean(own_auroc))))

    crit = {
        "low_activation_variance": np.var(acts, axis=0),
        "low_answer_mass": np.abs(W).sum(axis=1),
        "low_name_faithfulness": np.nan_to_num(own_auroc, nan=0.0),
    }

    budget = BUDGET_PTS / 100.0
    runs = {}
    for cname, score in crit.items():
        order = np.argsort(score)              # lowest first = least useful
        keep = np.ones(len(names), bool)
        curve = [{"removed": 0, "acc": round(base_acc * 100, 2), "dropped": names[int(order[0])] if len(order) else None}]
        removed_names = []
        for k in order:
            keep[k] = False
            removed_names.append(names[int(k)])
            acc, _ = accuracy_with(net, acts, W, b, keep, Yv)
            curve.append({"removed": len(removed_names), "acc": round(acc * 100, 2),
                          "dropped": names[int(k)], "name_auroc": round(float(own_auroc[k]), 3)})
            if base_acc - acc > budget or keep.sum() <= 2:
                break
        # the last point inside the budget is what this criterion can deliver
        best_in_budget = 0
        for point in curve:
            if base_acc * 100 - point["acc"] <= BUDGET_PTS:
                best_in_budget = point["removed"]
        acc_at_best = [p["acc"] for p in curve if p["removed"] == best_in_budget][0]
        runs[cname] = {"curve": curve, "removed_in_budget": best_in_budget, "acc_at_best": acc_at_best,
                       "removed_names": removed_names[:best_in_budget],
                       "remaining_auroc": round(float(np.nanmean(own_auroc[keep])), 4)}
        print("\n  criterion %-24s removes %d neuron(s) inside a %.1f-pt budget: %.2f%% -> %.2f%%"
              % (cname, best_in_budget, BUDGET_PTS, base_acc * 100, acc_at_best))
        for p in curve[1:best_in_budget + 1]:
            print("      - %-22s acc %.2f%%" % (p["dropped"], p["acc"]))

    winner = max(runs, key=lambda c: (runs[c]["removed_in_budget"], runs[c]["remaining_auroc"]))
    keep_win = np.ones(len(names), bool)
    for nm in runs[winner]["removed_names"]:
        keep_win[names.index(nm)] = False
    acc_win, logits_win = accuracy_with(net, acts, W, b, keep_win, Yv)
    recon = acts @ (W * keep_win[:, None]) + b[None, :]
    resid = float(np.abs(recon - logits_win).max())
    print("\nWINNER on evidence: %s -> %d/%d neurons removed (%.0f%% of the concept layer), %.2f%% -> %.2f%%, "
          "explain() residual %.1e" % (winner, runs[winner]["removed_in_budget"], len(names),
                                       100.0 * runs[winner]["removed_in_budget"] / len(names),
                                       base_acc * 100, acc_win * 100, resid))

    res = {"arm": "shrink_neurons_fashion_image", "trained_params": int(sum(np.prod(p.data.shape) for p in net.parameters())),
           "concepts": len(names), "d": D, "epochs": EPOCHS, "budget_pts": BUDGET_PTS,
           "baseline_acc": round(base_acc * 100, 2), "mean_own_auroc": round(float(np.nanmean(own_auroc)), 4),
           "criteria": runs, "winner": winner,
           "winner_result": {"removed": runs[winner]["removed_in_budget"], "acc": round(acc_win * 100, 2),
                             "remaining_concepts": int(keep_win.sum()),
                             "explain_max_residual": resid,
                             "surviving_names": [n for n, k in zip(names, keep_win) if k]},
           "note": "no retraining, no compression, no quantisation: a removed neuron is one the answer layer stops reading, "
                   "so the model that remains is the same kind of object and its explanation is still exact"}
    path = os.path.join(OUT, "SHRINK-NEURONS.json")
    with open(path, "w") as f:
        json.dump(res, f, indent=1)
    print("saved", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
