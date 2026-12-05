#!/usr/bin/env python3
"""Re-audit the ORIGINAL Phase 2 Fashion-MNIST model with the instruments built on 2026-11-12.

The Phase 2 gate reported concept fidelity as AUROC >= 0.55 for 12 of 14 concepts. AUROC is prevalence-insensitive, and on the
chat model the honest metric (balanced accuracy) exposed concepts that looked fine and were dead. The same instruments are now
applied to the model that gate was based on:

  1. concept honesty as BALANCED accuracy (a dead neuron scores 50)
  2. cross-firing: does a concept neuron predict another concept's label better than its own?
  3. per-rule ablation: is the median rule load-bearing, or is the layer inert?
  4. measured concept attribution and its additivity on held-out images
  5. rule plausibility: do a rule's wired concepts co-occur in real data?

Prediction recorded before the run: at least 4 of 14 concepts fall below 70% balanced honesty even though 12 passed AUROC;
the median per-rule ablation loss is above 0 (rules untied and individually wired); concept interaction is 5-15% (worse than
the chat model's 3.7%, because 30 rules x 10 answers is a much smaller bottleneck); median rule-pair lift below 1.
"""
import os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from glassnet import data as gdata
from glassnet import concepts as gcon
import json
_ALT = os.environ.get("GLASSNET_CONCEPTS", "")
# the metadata sits beside the cache with the same stem; deriving it by replacing a hard-coded filename broke as soon as a
# second cache (concepts_sel12.npz) existed, and the failure looked like nine mysterious parse errors
_ALT_META = (_ALT[:-4] + ".json") if _ALT.endswith(".npz") else (_ALT + ".json" if _ALT else "")

CKPT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "runs", "phase2", "final_seed0.npz")
# An explicit concept-name list, for checkpoints trained with --concept-names. Without this the tool assumed the shipped 14
# labels, and on an 18-concept checkpoint it crashed with "index 14 is out of bounds for axis 1 with size 14" - the rule-pair
# section was reading a 14-column label matrix against an 18-input rule layer (found 2026-11-14).
_NAMES = [n.strip() for n in os.environ.get("GLASSNET_CONCEPT_NAMES", "").split(",") if n.strip()]
N_HELD = 10000     # full test set, so the accuracy is comparable to the recorded post_prune_acc

def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)

def main():
    d = np.load(CKPT, allow_pickle=True)
    Wh, bh = d["concept.W"], d["concept.b"]
    Wr, br = d["rules.W"], d["rules.b"]
    Wa, ba = d["answer.W"], d["answer.b"]
    if _ALT and os.path.exists(_ALT_META):
        _meta = json.load(open(_ALT_META))
        names = _meta["names"]
        print("concept set: %s (%d concepts, diversity limit %.2f)" % (_ALT, len(names), _meta.get("diversity_limit", -1)))
    else:
        names = _NAMES if _NAMES else list(gcon.NAMES)[:Wh.shape[1]]
    print("checkpoint %s   concepts %d   rules %d   classes %d" % (os.path.basename(CKPT), Wh.shape[1], Wr.shape[1], Wa.shape[1]))
    Xtr, ytr, Xte, yte = gdata.load(ROOT)
    # SCALE: glassnet.data.load already returns 0..1, and this checkpoint expects exactly that (feeding 0..1 gives 81.15%,
    # feeding x255 gives 75.76%, and dividing by 255 again gives 9.60% = chance). An earlier version of this tool multiplied
    # by 255 because I mislabelled my own diagnostic output; the accuracy check against the recorded post_prune_acc is what
    # caught it. No rescaling is applied.
    Xtr = Xtr.reshape(len(Xtr), -1).astype(np.float32)
    Xte = Xte.reshape(len(Xte), -1).astype(np.float32)
    if _ALT:
        # labels must come from the SAME pool as the concept set under test, or the honesty numbers compare a neuron against a
        # different feature than the one it was trained to match
        from glassnet import concept_pool as cpool
        _rtr, _pn = cpool.compute_pool(Xtr)
        _rte, _ = cpool.compute_pool(Xte)
        _sel = [_pn.index(nm) for nm in names]
        Ctr, lo, hi = cpool.normalise(_rtr[:, _sel])
        Cte, _, _ = cpool.normalise(_rte[:, _sel], lo, hi)
    else:
        Ctr, lo, hi = gcon.compute(Xtr, None, None)
        if _NAMES:
            # custom set: labels must be computed for the SAME names the checkpoint was trained on
            Cte, _, _ = gcon.compute_selected(Xte, _NAMES)
        else:
            Cte, _, _ = gcon.compute(Xte, lo, hi)
    Xs, ys, Cs = Xte[:N_HELD], yte[:N_HELD], Cte[:N_HELD]

    # ARCHITECTURE, read from glassnet/phase2_model.py: pixels -> concept.W (784 x K) -> sigmoid = the named concept
    # activations; those feed rules (sigmoid, or linear when rule_linear) -> answer.W. The checkpoint does not store the
    # rule_linear flag, so both modes are tried and the one that reproduces the recorded accuracy is used, with the choice
    # printed - never assumed.
    def sig(z):
        return 1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))

    z_c = Xs @ Wh + bh
    H = sig(z_c)
    _center = float(d["center_rules"]) if "center_rules" in d.files else 0.0
    _c = -0.5 if _center > 0.5 else 0.0
    if _center > 0.5:
        print("architecture: centered rule outputs (answer reads rule - 0.5)")
    modes = {}
    for name, fn in (("sigmoid", lambda h: sig(h @ Wr + br) + _c), ("linear", lambda h: h @ Wr + br + _c)):
        R = fn(H)
        modes[name] = (100.0 * float(((R @ Wa + ba).argmax(axis=1) == ys).mean()), R)
    # Choose the mode that REPRODUCES the recorded accuracy, not the one that scores highest. Picking the maximum was
    # flattering by up to 0.2 points and, worse, would silently audit a model with a forward pass the trainer never used.
    _rec = 100.0 * float(d["post_prune_acc"])
    mode = min(modes, key=lambda m: abs(modes[m][0] - _rec))
    print("rule mode: %s reproduces %.2f%% (sigmoid %.2f%%, linear %.2f%%)   recorded post_prune_acc: %.2f%% -> %s"
          % (mode, modes[mode][0], modes["sigmoid"][0], modes["linear"][0], _rec,
             "MATCH" if abs(modes[mode][0] - _rec) < 0.05 else "MISMATCH %.2f points" % abs(modes[mode][0] - _rec)))
    rule_fn = (lambda h: sig(h @ Wr + br) + _c) if mode == "sigmoid" else (lambda h: h @ Wr + br + _c)
    R0 = modes[mode][1]
    L0 = R0 @ Wa + ba
    pred = L0.argmax(axis=1)
    acc = modes[mode][0]
    print("held-out accuracy on %d images: %.2f%%" % (len(ys), acc))

    # 1 + 2: concept honesty and cross-firing, with a metric that MATCHES the label type.
    # A first attempt reused the chat model's balanced accuracy (threshold both sides at 0.5). That is wrong here: the
    # Fashion-MNIST concept targets are CONTINUOUS features in [0,1] and the network regresses them, so a 0.5 threshold
    # marked every neuron dead at exactly 50.0% - a metric error, not a finding. The honest measure for continuous labels is
    # rank agreement (Spearman), which is what the original audit's AUROC was approximating.
    def rank(v):
        return np.argsort(np.argsort(v)).astype(np.float64)
    def spearman(a, b):
        ra, rb = rank(a), rank(b)
        ra -= ra.mean(); rb -= rb.mean()
        d = (np.sqrt((ra ** 2).sum() * (rb ** 2).sum()))
        return float((ra * rb).sum() / d) if d > 0 else 0.0

    hon = np.zeros(len(names)); prev = np.zeros(len(names))
    print("\n%-16s %10s %10s" % ("concept", "feature mean", "spearman vs own label"))
    for k in range(len(names)):
        hon[k] = spearman(H[:, k], Cs[:, k])
        prev[k] = float(Cs[:, k].mean())
        print("%-16s %9.3f %9.3f" % (names[k], prev[k], hon[k]))
    best_other = np.zeros(len(names)); who = [""] * len(names)
    for k in range(len(names)):
        vals = [(-9.0 if j == k else abs(spearman(H[:, k], Cs[:, j])), j) for j in range(len(names))]
        best_other[k], j = max(vals, key=lambda z: z[0])
        who[k] = names[j]
    print("\nmean |spearman| with own label %.3f   concepts below 0.50: %d of %d"
          % (np.abs(hon).mean(), int((np.abs(hon) < 0.50).sum()), len(hon)))
    n_cf = sum(1 for k in range(len(names)) if best_other[k] > abs(hon[k]) + 0.05)
    print("concepts that track ANOTHER feature better than their own: %d of %d" % (n_cf, len(names)))
    for k in range(len(names)):
        if best_other[k] > abs(hon[k]) + 0.05:
            print("   %-16s own %+.3f   tracks %-16s %+.3f" % (names[k], hon[k], who[k], best_other[k]))

    # 3: per-rule ablation (zero one rule's input weights; the rule's bias remains, as it does for a pruned rule)
    losses = []
    for r in range(Wr.shape[1]):
        W2 = Wr.copy(); W2[:, r] = 0.0
        R = (sig(H @ W2 + br) + _c) if mode == "sigmoid" else (H @ W2 + br + _c)
        a = 100.0 * float(((R @ Wa + ba).argmax(axis=1) == ys).mean())
        losses.append(acc - a)
    losses = np.asarray(losses)
    print("\nper-rule ablation: min %+.2f  median %+.2f  max %+.2f points   (dead rules: %d of %d)"
          % (losses.min(), float(np.median(losses)), losses.max(), int((np.abs(losses) < 0.01).sum()), len(losses)))

    # 4: measured concept attribution and additivity
    base = L0[np.arange(len(ys)), pred]
    indiv = np.zeros(len(ys))
    for k in range(len(names)):
        W2 = Wr.copy(); W2[k, :] = 0.0            # abandon this concept's use in every rule
        R = (sig(H @ W2 + br) + _c) if mode == "sigmoid" else (H @ W2 + br + _c)
        indiv += (R @ Wa + ba)[np.arange(len(ys)), pred] - base
    Wall = np.zeros_like(Wr)
    R = sig(H @ Wall + br) if mode == "sigmoid" else (H @ Wall + br)
    total = (R @ Wa + ba)[np.arange(len(ys)), pred] - base
    inter = abs(indiv.mean() - total.mean()) / max(abs(total.mean()), 1e-9)
    print("additivity: mean individual-effect sum %+.3f   all concepts abandoned %+.3f   interaction %.1f%%"
          % (indiv.mean(), total.mean(), 100.0 * inter))

    # 5: rule plausibility. The concept targets are continuous, so a rule's two wired features are binarised by a MEDIAN
    # SPLIT (stated explicitly - a 0.5 threshold is meaningless on features whose mean is 0.1 or 0.8).
    lab = (Cs > np.median(Cs, axis=0)).astype(np.float64)
    lifts = []
    for r in range(Wr.shape[1]):
        w = np.argsort(-np.abs(Wr[:, r]))[:2]
        a, b = lab[:, w[0]], lab[:, w[1]]
        pa, pb = max(a.mean(), 1e-6), max(b.mean(), 1e-6)
        joint = float((a * b).mean())
        lifts.append(joint / (pa * pb))
    lifts = np.asarray(lifts)
    print("rule-pair lift: median %.2f   rules below 1.0 (concepts do not co-occur): %d of %d"
          % (float(np.median(lifts)), int((lifts < 1.0).sum()), len(lifts)))

if __name__ == "__main__":
    main()
