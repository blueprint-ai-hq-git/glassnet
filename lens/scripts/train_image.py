"""train_image.py — the IMAGE model, on our own engine, with named concepts.

Compares, on the same data, same epochs, same seed:
  READABLE  -- image -> patches -> 15-18 NAMED concept neurons -> answer
  PLAIN     -- a normal MLP with the SAME parameter count

The rule from the project: always compare against a normal network with a similar parameter count,
and report both parameter counts. A win smaller than the seed noise is called "no difference".
"""
import argparse
import json
import os
import sys
import time

import numpy as np

# resolved from this file, never hardcoded: the public copy must run on any machine
PROJ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJ)
sys.path.insert(0, os.path.join(PROJ, "scripts"))

import image_concepts                                     # noqa: E402
import lens                                               # noqa: E402
import lens.tensor as T                                   # noqa: E402
from lens import backend as B                             # noqa: E402
from lens.model import Dense                              # noqa: E402
from lens.vision import VisionNet                         # noqa: E402

OUT = os.path.join(PROJ, "lens", "runs", "image")
os.makedirs(OUT, exist_ok=True)


def log(m):
    print(m, flush=True)


def load_fashion():
    cache = os.path.join(PROJ, "data", "fashion_mnist_cache.npz")
    d = np.load(cache)
    Xtr, ytr = d["X_train"].astype(np.float32), d["y_train"].astype(np.int64)
    Xte, yte = d["X_test"].astype(np.float32), d["y_test"].astype(np.int64)
    if Xtr.max() > 1.5:
        Xtr, Xte = Xtr / 255.0, Xte / 255.0
    return Xtr, ytr, Xte, yte


class PlainMLP:
    """The control: same job, no named concepts. A plain hidden layer."""

    def __init__(self, n_in, hidden, n_out, seed=0):
        rng = np.random.default_rng(seed)
        self.l1 = Dense(n_in, hidden, rng, name="plain1")
        self.l2 = Dense(hidden, n_out, rng, name="plain2")

    def parameters(self):
        return self.l1.parameters() + self.l2.parameters()

    def forward(self, X):
        x = T.Tensor(B.to_dev(np.asarray(X, dtype=np.float32)))
        return self.l2(T.relu(self.l1(x)))

    def loss(self, X, y):
        lg = self.forward(X)
        return T.softmax_ce(lg, y), {"ce": 0.0}


def shift_augment(X, max_shift, rng):
    """Random-translate each image by up to max_shift pixels, zero-filling the wrapped edge.

    WHY (measured 2026-11-18, tools/vision_robustness.py): the clean accuracy of 84.60% falls to 76.83% under a ONE pixel shift and to 56.77% under TWO. The model is aligned to a
    fixed patch grid, so a shift moves pixels across patch boundaries and destroys what each patch sees. Concepts like top_half_heavier and left_right_symmetric are alignment-
    sensitive by construction, so the architecture has a specific, nameable weakness rather than a vague one - and translation augmentation during training is the cheap test of
    whether that weakness is fixable.
    """
    if max_shift <= 0:
        return X
    I = np.asarray(X, dtype=np.float32).reshape(-1, 28, 28).copy()
    out = np.empty_like(I)
    for i in range(len(I)):
        dx = int(rng.integers(-max_shift, max_shift + 1))
        dy = int(rng.integers(-max_shift, max_shift + 1))
        J = np.roll(np.roll(I[i], dy, axis=0), dx, axis=1)
        if dy > 0: J[:dy, :] = 0.0
        elif dy < 0: J[dy:, :] = 0.0
        if dx > 0: J[:, :dx] = 0.0
        elif dx < 0: J[:, dx:] = 0.0
        out[i] = J
    return out.reshape(X.shape)


def audit(net, X, y, concepts):
    """Does each neuron mean what its label says? AUROC vs its own formula + firing rate."""
    out = net.forward_arrays(X)
    h = out["concepts"]
    Aw = B.to_cpu(net.answer.W.data)                     # (K, C)
    res = []
    for k, c in enumerate(concepts):
        lab = c.labels(X)
        a = h[:, k]
        # AUROC by rank comparison, no library
        pos, neg = a[lab > 0.5], a[lab < 0.5]
        if len(pos) == 0 or len(neg) == 0:
            au = None
        else:
            order = np.argsort(np.concatenate([pos, neg]))
            ranks = np.empty(len(order), dtype=np.float64)
            ranks[order] = np.arange(1, len(order) + 1)
            rp = ranks[:len(pos)].sum()
            au = float((rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))
        fires = float((a > 0.5).mean())
        contrib = float(np.abs(Aw[k]).mean() * a.mean())
        passed = (au is not None and au >= 0.55) and (fires >= 0.02) and (contrib >= 0.05)
        res.append({"name": c.name, "auroc": au, "fires": fires, "contrib": contrib,
                    "support": c.support, "pass": bool(passed)})
    npass = sum(r["pass"] for r in res)
    return {"concepts": res, "n_pass": npass, "n_concepts": len(res),
            "coverage": 1.0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, default=None, help="default comes from --preset")
    ap.add_argument("--patch", type=int, default=None, help="default comes from --preset")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=0.3)
    ap.add_argument("--lr-decay", type=float, default=0.5)
    ap.add_argument("--lam-concept", type=float, default=0.3)
    ap.add_argument("--patch-relu", action="store_true",
                    help="one ReLU between the patch projection and the concept layer (default off: "
                         "every checkpoint before 2026-12-02 was trained without it)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--val-n", type=int, default=0,
                    help="hold out this many examples from the TRAINING set as a validation split, used only to choose the checkpoint epoch. Without it "
                         "the only way to pick a best epoch is the test set, which is leakage; 0 keeps every earlier run reproducible.")
    ap.add_argument("--shuffle-labels", action="store_true",
                    help="memorisation CAPACITY control: randomly permute the training labels so no rule can be learned. Default off, so every earlier "
                         "checkpoint still reproduces. A run with this on is not a model result and its numbers must never be read as accuracy.")
    ap.add_argument("--device", default="gpu")
    ap.add_argument("--out", default="img1")
    ap.add_argument("--train-n", type=int, default=60000)
    ap.add_argument("--extra", default="none", choices=["none", "real", "dummy"],
                    help="K-transfer test (2026-10-08): append the FROZEN extended concepts "
                         "(real) or random pixel projections (dummy) to the base 12, using the "
                         "SAME support-floor filter the seetalk sweep used. Nothing else about "
                         "this proven loop changes.")
    ap.add_argument("--extra-k", type=int, default=10)
    ap.add_argument("--min-support", type=float, default=None,
                    help="concept support floor. Lower keeps MORE named concepts and WIDENS the readable layer - the test of whether the "
                         "matched gap is width (13 concept units vs the control's 21 hidden units) or the readability constraint itself.")
    ap.add_argument("--augment-shift", type=int, default=0,
                    help="random translation augmentation, max pixels. Measured basis: clean 84.60%% -> 76.83%% at 1px -> 56.77%% at 2px without it.")
    ap.add_argument("--no-plain", action="store_true")
    ap.add_argument("--preset", default="parity", choices=["parity", "legacy"],
                    help="parity (default, 2026-11-18) is the configuration that MEASURED -0.08 points against a matched plain control: patch 14, d 56, "
                         "concept support floor 0.002 giving 21 named concepts. legacy is the old patch 7 / d 64 / floor 0.02 shape that measured -1.47 to -1.53. "
                         "Explicit --d / --patch / --min-support always win over the preset.")
    a = ap.parse_args()
    if a.preset == "parity":
        a.d = 56 if a.d is None else a.d
        a.patch = 14 if a.patch is None else a.patch
        a.min_support = 0.002 if a.min_support is None else a.min_support
    else:
        a.d = 64 if a.d is None else a.d
        a.patch = 7 if a.patch is None else a.patch
        a.min_support = 0.02 if a.min_support is None else a.min_support

    log("=" * 100)
    log("THE IMAGE MODEL — patches in, NAMED concepts in the middle, classes out")
    log("=" * 100)
    T.set_device(a.device)

    Xtr, ytr, Xte, yte = load_fashion()
    if a.train_n < len(Xtr):
        sel = np.random.default_rng(0).permutation(len(Xtr))[:a.train_n]
        Xtr, ytr = Xtr[sel], ytr[sel]
    val = None
    if a.val_n and a.val_n < len(Xtr):
        # VALIDATION SPLIT, added 2026-12-03. The 60-epoch run peaked at epoch 48 on the TEST set, which cannot be used to choose a checkpoint without
        # leaking. This peels examples off the TRAINING set instead, so the test split stays untouched and is read once, at the chosen epoch.
        n = a.val_n
        Xtr, ytr, Xval, yval = Xtr[:-n], ytr[:-n], Xtr[-n:], ytr[-n:]
        val = (Xval, yval)
        log(f"  VALIDATION SPLIT: {n} examples held out of training for checkpoint selection (train now {len(Xtr)})")
    if a.shuffle_labels:
        # MEMORISATION CAPACITY TEST. The labels carry no learnable rule, so any training accuracy above chance is capacity to memorise. Zhang et al.
        # established this control; it is the only direct way to ask whether this architecture is even ABLE to store examples.
        ytr = np.random.default_rng(1234 + a.seed).permutation(ytr)
        log("  *** SHUFFLED LABELS: a CAPACITY control, not a model result. Chance is 10 percent. ***")
    log(f"  Fashion-MNIST (MIT)  train {Xtr.shape}  test {Xte.shape}  "
        f"classes {len(np.unique(ytr))}  pixels in [{Xtr.min():.2f},{Xtr.max():.2f}]")

    log("")
    log("  --- the NAMED concepts, each with its formula ---")
    concepts, cspec = image_concepts.build(Xtr, min_support=a.min_support, verbose=True)
    log(f"  {cspec['kept']} kept, {cspec['dropped']} dropped of {cspec['n_defined']} defined")
    if a.extra != "none":
        # K-TRANSFER TEST (2026-10-08): does the seetalk finding "K=12 is starved, +10 dims buys
        # +4.4, real ~= dummy" hold for the SEE-ONLY model too? Same proven loop; only the concept
        # set changes. Extended definitions come from the FROZEN registry (concepts_more/
        # concepts_sweep), support floor 0.02 exactly as the sweep used. NOTE: such a checkpoint
        # loads only through train_seetalk's extended registry, not lens.vision.load_vision.
        if a.extra == "real":
            from concepts_more import FormulaConcept, extended_specs
            pool = extended_specs()
        else:
            from concepts_sweep import FormulaConcept, dummy_specs_n
            pool = dummy_specs_n(Xtr, seed=123, count=a.extra_k)
        n0 = len(concepts)
        for name, fn, f in pool:
            if len(concepts) >= n0 + a.extra_k:
                break
            lab = np.asarray(fn(Xtr), dtype=np.float32)
            s = float(lab.mean())
            if s < 0.02 or s > 0.98:
                continue
            concepts.append(FormulaConcept(name, fn, f, support=s))
        cspec["extra_kind"] = a.extra
        cspec["extra_kept"] = len(concepts) - n0
        log(f"  EXTRA {a.extra}: +{len(concepts) - n0} concepts -> K={len(concepts)}")

    net = VisionNet(concepts, n_classes=10, d=a.d, patch=a.patch, seed=a.seed, patch_relu=a.patch_relu,
                    lam_concept=a.lam_concept)
    npar = int(sum(p.data.size for p in net.parameters()))
    log("")
    log(f"  READABLE: {npar:,} params   patches {net.P} x {a.d}  ->  {net.K} concepts  ->  10")
    log(f"            the middle layer is {net.K} named neurons; that is what a human reads.")

    # matched plain control: 784 -> h -> 10, same total parameter count
    n_in, n_out = 784, 10
    h_hidden = max(2, round((npar - n_out - 10) / (n_in + n_out)))
    plain = PlainMLP(n_in, h_hidden, n_out, seed=a.seed)
    ppar = int(sum(p.data.size for p in plain.parameters()))
    log(f"  PLAIN   : {ppar:,} params  784 -> {h_hidden} -> 10   ({abs(ppar-npar)/npar*100:.2f}% "
        f"difference in size)")

    results = {}
    arms = [("readable", net, lambda m, X: m.forward(X))]
    if not a.no_plain:
        arms.append(("plain", plain, lambda m, X: m.forward(X)))
    for tag, model, forward_fn in arms:
        log("")
        log(f"  --- training {tag} ---")
        rng = np.random.default_rng(a.seed)
        hist = []
        best_val = (0.0, 0)   # (accuracy, epoch) chosen on the VALIDATION split only
        for ep in range(1, a.epochs + 1):
            t0 = time.perf_counter()
            order = rng.permutation(len(Xtr))
            lr_now = a.lr * (1.0 - a.lr_decay * (ep - 1) / max(a.epochs - 1, 1))
            tot, nb = 0.0, 0
            for s in range(0, len(Xtr), a.batch):
                idx = order[s:s + a.batch]
                for p in model.parameters():
                    p.grad = None
                Xb = shift_augment(Xtr[idx], a.augment_shift, rng) if a.augment_shift > 0 else Xtr[idx]
                loss, parts = model.loss(Xb, ytr[idx])
                loss.backward()
                for p in model.parameters():
                    if p.grad is not None:
                        p.data = p.data - lr_now * p.grad
                tot += float(B.to_cpu(loss.data))
                nb += 1
            # eval
            def predict(model, X):
                """Logits as host numpy. VisionNet.forward returns a dict; PlainMLP returns a
                Tensor -- so ask for arrays where that exists instead of guessing the type."""
                if hasattr(model, "forward_arrays"):
                    return model.forward_arrays(X)["logits"]
                out = model.forward(X)
                return B.to_cpu(out.data if hasattr(out, "data") else out)

            def acc(X, y):
                right = 0
                for s in range(0, len(X), 512):
                    idx = np.arange(s, min(s + 512, len(X)))
                    lg = predict(model, X[idx])
                    right += int((lg.argmax(axis=1) == y[idx]).sum())
                return right / len(X)
            tra = acc(Xtr[:10000], ytr[:10000])
            tea = acc(Xte, yte)
            # VALIDATION ACCURACY, added 2026-12-03: without it a "best epoch" can only be chosen on the test set, which is leakage. The test figure is
            # recorded but selection reads val_acc only.
            vaa = acc(val[0], val[1]) if val is not None else None
            rec = {"epoch": ep, "loss": tot / max(nb, 1), "train_acc": tra, "test_acc": tea,
                   "lr": lr_now, "seconds": time.perf_counter() - t0}
            if vaa is not None:
                rec["val_acc"] = vaa
                if vaa > best_val[0]:
                    best_val = (vaa, ep)
                    rec["best_val"] = True
            hist.append(rec)
            log(f"    ep {ep:>2}/{a.epochs}  loss {rec['loss']:.4f}  train {tra*100:6.2f}%  "
                f"TEST {tea*100:6.2f}%  lr {lr_now:.3f}  ({rec['seconds']:.0f}s)")
            results[tag] = {"history": hist, "params": npar if tag == "readable" else ppar}
            if tag == "readable":
                # checkpoint every epoch, and the last one is what the virtual-camera and any
                # downstream test loads. A crash never costs more than one epoch.
                from lens.vision import save_vision
                save_vision(net, os.path.join(OUT, f"{a.out}_ep{ep}.npz"), kind="vision")

    log("")
    log("=" * 100)
    log("THE FIDELITY AUDIT — does each image neuron mean what its name says?")
    log("=" * 100)
    aud = audit(net, Xte, yte, concepts)
    for c in aud["concepts"]:
        au = "None " if c["auroc"] is None else f"{c['auroc']:.4f}"
        log(f"    {c['name']:<24} AUROC {au}  fires {c['fires']:>6.3f}  "
            f"contrib {c['contrib']:.3f}  {'PASS' if c['pass'] else 'FAIL'}")
    log(f"    -> {aud['n_pass']}/{aud['n_concepts']} pass")

    log("")
    log("=" * 100)
    log("READABLE vs PLAIN")
    log("=" * 100)
    r = results["readable"]
    log(f"    readable  {r['params']:>8,} params   TEST {r['history'][-1]['test_acc']*100:6.2f}%")
    if "plain" in results:
        p = results["plain"]
        log(f"    plain     {p['params']:>8,} params   TEST {p['history'][-1]['test_acc']*100:6.2f}%")
        delta = (r['history'][-1]['test_acc'] - p['history'][-1]['test_acc']) * 100
        log(f"    delta {delta:+.2f} points")
    log(f"    concepts passing {aud['n_pass']}/{aud['n_concepts']}")

    json.dump({"args": vars(a), "concepts": cspec, "audit": aud, "results": results,
               "readable_params": npar, "plain_params": ppar},
              open(os.path.join(OUT, f"{a.out}_log.json"), "w"), indent=1)
    log("")
    log(f"  saved + {a.out}_log.json")
    log("=" * 100)


if __name__ == "__main__":
    main()
