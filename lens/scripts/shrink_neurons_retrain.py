#!/usr/bin/env python3
"""shrink_neurons_retrain.py - can the readable model lose neurons and get its accuracy BACK?

WHY THIS EXISTS. `shrink_neurons.py` removed neurons WITHOUT retraining and found only 1 of 16 could go inside a 1-point
budget: the concept layer is not over-provisioned, every neuron is carrying weight. That is an honest negative result, but
it is not the whole question, because real pruning deletes a neuron and then lets the rest of the network adapt. This script
tests exactly that, at eight levels of aggression, so the answer is a curve instead of a yes/no.

PROTOCOL (identical for every k, so the only variable is how many neurons were removed):
  1. train the readable model once, 6 epochs  -> baseline held-out accuracy;
  2. copy its weights;
  3. delete the k least useful concept neurons by the winning criterion, and KEEP them deleted (their answer rows are pinned
     to zero after every optimiser step, so training cannot quietly resurrect them);
  4. fine-tune the survivors for 3 epochs;
  5. report accuracy before and after the fine-tune, and the parameter count actually saved.

WHAT COUNTS AS A WIN: a k is kept if the shrunken model lands within 0.50 points of the full model. The reported answer is
the largest such k, and the parameter saving that comes with it. Everything else is printed so a reader can see where it
breaks, not just where it stopped.

RUN: python lens/scripts/shrink_neurons_retrain.py        (~1-2 min, niced)
"""
import json
import os
import sys

import numpy as np

PROJ = os.environ.get("GLASSNET_PROJ") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if not os.path.isdir(os.path.join(PROJ, "lens")):
    raise SystemExit("cannot locate the checkout: set GLASSNET_PROJ to the folder that contains lens/")
sys.path.insert(0, PROJ)
sys.path.insert(0, os.path.join(PROJ, "lens", "scripts"))

from lens import backend            # noqa: E402
from lens import tensor as T        # noqa: E402
from lens.vision import VisionNet   # noqa: E402
from image_concepts import build as build_image_concepts   # noqa: E402

OUT = os.path.join(PROJ, "lens", "runs", "image")
CACHE = os.path.join(PROJ, "fashion_mnist_cache.npz")
N_TRAIN, N_VAL = 8000, 2000
BASE_EPOCHS = int(os.environ.get("SHRINK_BASE_EPOCHS", "6"))
FINETUNE_EPOCHS = int(os.environ.get("SHRINK_FINETUNE_EPOCHS", "3"))
KS = [int(k) for k in os.environ.get("SHRINK_KS", "1,2,3,4,6,8,10,12").split(",")]
BATCH = 64
LR = 0.20
SEED = int(os.environ.get("SHRINK_SEED", "0"))
LAM_CONCEPT = 0.5
D = 16
TOLERANCE_PTS = 0.50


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


def train(net, Xt, Yt, Xv, Yv, epochs, lr, pinned=None, rng_seed=1, tag=""):
    """pinned: array of concept indices whose answer rows must stay at zero (a deleted neuron)."""
    opt = SGDManual(net.parameters(), lr)
    rng = np.random.default_rng(rng_seed)
    acc = 0.0
    for ep in range(1, epochs + 1):
        if ep == epochs and epochs > 1:
            opt.lr *= 0.5
        for ids in batches(len(Xt), BATCH, rng):
            opt.zero_grad()
            loss, _ = net.loss(Xt[ids], Yt[ids])
            loss.backward()
            opt.step()
            if pinned is not None and len(pinned):
                net.answer.W.data[pinned, :] = 0.0     # a deleted neuron stays deleted
        acc = float((net.forward_arrays(Xv)["logits"].argmax(axis=1) == Yv).mean())
        if tag:
            print("    %s ep%d val_acc %.4f" % (tag, ep, acc))
    return acc


def main():
    os.makedirs(OUT, exist_ok=True)
    Xtr, ytr, Xte, yte = load_fashion()
    rng = np.random.default_rng(SEED)
    tri = rng.choice(len(Xtr), size=min(N_TRAIN, len(Xtr)), replace=False)
    vai = rng.choice(len(Xte), size=min(N_VAL, len(Xte)), replace=False)
    Xt, Yt, Xv, Yv = Xtr[tri], ytr[tri], Xte[vai], yte[vai]
    concepts, cmeta = build_image_concepts(Xt, verbose=False)
    names = [c.name for c in concepts]
    K = len(names)

    print("base model: %d named concepts, d=%d, %d epochs" % (K, D, BASE_EPOCHS))
    net = VisionNet(concepts, 10, d=D, patch=7, image=28, channels=1, seed=SEED, lam_concept=LAM_CONCEPT)
    base_acc = train(net, Xt, Yt, Xv, Yv, BASE_EPOCHS, LR, tag="base")
    W0 = net.answer.W.data.copy()
    b0 = net.answer.b.data.copy()
    cW0 = net.concept.W.data.copy()
    cb0 = net.concept.b.data.copy()
    front = [p.data.copy() for p in net.front.parameters()]
    total_params = int(sum(np.prod(p.data.shape) for p in net.parameters()))
    per_neuron = int(net.concept.W.data.shape[0] + 10)     # column of the concept layer + row of the answer layer

    # rank neurons by the criterion that won the no-retrain test, measured on held-out activations
    acts = net.forward_arrays(Xv)["concepts"]
    order = np.argsort(np.var(acts, axis=0))
    print("baseline held-out accuracy %.4f | total params %d | %d params per concept neuron\n"
          % (base_acc, total_params, per_neuron))

    results = []
    for k in KS:
        if k >= K:
            continue
        removed = [int(i) for i in order[:k]]
        # restore the trained model, then delete
        net.answer.W.data = W0.copy()
        net.answer.b.data = b0.copy()
        net.concept.W.data = cW0.copy()
        net.concept.b.data = cb0.copy()
        for p, d in zip(net.front.parameters(), front):
            p.data = d.copy()
        net.answer.W.data[removed, :] = 0.0
        before = float((net.forward_arrays(Xv)["logits"].argmax(axis=1) == Yv).mean())
        after = train(net, Xt, Yt, Xv, Yv, FINETUNE_EPOCHS, LR * 0.5, pinned=removed, rng_seed=SEED + k,
                      tag="k=%d" % k)
        saved = k * per_neuron
        rec = {"k": k, "acc_after_delete": round(before * 100, 2), "acc_after_finetune": round(after * 100, 2),
               "delta_vs_base_pts": round((after - base_acc) * 100, 2), "params_saved": saved,
               "params_pct_saved": round(100.0 * saved / total_params, 2),
               "removed_names": [names[i] for i in removed],
               "within_tolerance": bool((base_acc - after) * 100 <= TOLERANCE_PTS)}
        results.append(rec)
        print("  k=%-2d deleted %-34s %5.2f%% -> %5.2f%% after finetune (%+5.2f pts), saved %d params (%.1f%%)"
              % (k, ",".join(rec["removed_names"][:2]) + ("..." if k > 2 else ""), before * 100, after * 100,
                 rec["delta_vs_base_pts"], saved, rec["params_pct_saved"]))

    ok = [r for r in results if r["within_tolerance"]]
    best = max(ok, key=lambda r: r["k"]) if ok else None
    summary = {
        "arm": "shrink_neurons_retrain_fashion_image",
        "base_acc": round(base_acc * 100, 2), "concepts": K, "d": D,
        "total_params": total_params, "params_per_neuron": per_neuron,
        "tolerance_pts": TOLERANCE_PTS, "finetune_epochs": FINETUNE_EPOCHS,
        "levels": results,
        "largest_free_removal": best["k"] if best else 0,
        "accuracy_at_largest": best["acc_after_finetune"] if best else round(base_acc * 100, 2),
        "params_saved_at_largest": best["params_saved"] if best else 0,
        "pct_params_saved_at_largest": best["params_pct_saved"] if best else 0.0,
        "verdict": ("the layer can lose %d of %d neurons (%.0f%%) and recover to within %.2f points with %d epochs of "
                    "fine-tuning, saving %d of %d parameters"
                    % (best["k"], K, 100.0 * best["k"] / K, TOLERANCE_PTS, FINETUNE_EPOCHS,
                       best["params_saved"], total_params)) if best else
                   "no removal level recovered inside tolerance: the concept layer is not over-provisioned",
        "note": "this is neuron DELETION plus adaptation, not compression: what remains is the same readable object with "
                "fewer named neurons, and its explanation is still exact",
    }
    path = os.path.join(OUT, "SHRINK-RETRAIN-s%d.json" % SEED)
    with open(path, "w") as f:
        json.dump(summary, f, indent=1)
    print("\n" + summary["verdict"])
    print("saved", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
