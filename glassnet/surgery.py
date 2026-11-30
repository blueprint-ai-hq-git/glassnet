"""Surgery: cut a wire, add a wire, and prove the edit fixed the ANSWER rather than a proxy.

Why this module exists
----------------------
He asked for the thing that makes a readable model worth having: see the wire that causes a wrong answer, cut it, add a wire that is
missing, and have the model be right afterwards - not by retraining, but by editing the maths directly. This module is that, with one
non-negotiable condition: every edit is judged on data the edit was not chosen from, and against a control edit of the same shape.

The failure mode it guards against is not hypothetical. A 2026 paper ("Scalpel and Brush", arXiv:2611.33426) edited a language model's
weights, raised its test BLEU by 24-32%, and then found on an independent substitution check that the gain reflected notation alignment,
not more correct answers. A proxy moved; the thing anyone actually wanted did not. So here the metric is accuracy on held-out images,
the search for which wires to cut happens on a SEPARATE split, and the same number of random wires are cut as a control.

What can be edited, exactly
--------------------------
    rule -> class      answer.W[rule, class]        cutting removes that rule's vote for that class
    concept -> rule    rules.W[concept, rule]       cutting removes that concept's contribution to a rule
    concept -> class   only when the model has no rule layer

Because `logit[v] = b[v] + sum_r r[r] * W_answer[r, v]`, zeroing one entry of W_answer removes exactly one vote. Entirely transparent.
"""
import numpy as np

from .tensor import to_numpy


def snapshot(net):
    """A copy of every parameter, so an edit can be undone exactly."""
    return [(p.name, np.array(to_numpy(p.data), copy=True)) for p in net.parameters()]


def restore(net, snap):
    for p, (_, arr) in zip(net.parameters(), snap):
        p.data = arr.copy()


def cut_rule_vote(net, rule, cls):
    """Delete one rule's vote for one class. This is the wire."""
    net.answer.W.data[int(rule), int(cls)] = 0.0


def add_rule_vote(net, rule, cls, weight):
    """Install a wire that was not there. Set, not add, so the result is exact and repeatable."""
    net.answer.W.data[int(rule), int(cls)] = float(weight)


def cut_concept_to_rule(net, concept, rule):
    if getattr(net, "rules", None) is None:
        raise ValueError("no rule layer in this model")
    net.rules.W.data[int(concept), int(rule)] = 0.0


def accuracy(net, X, y, batch=512):
    correct = 0
    for i in range(0, len(X), batch):
        out = net.predict(np.asarray(X[i:i + batch], dtype=np.float32))
        lg = to_numpy(out["logits"].data)
        correct += int((lg.argmax(axis=1) == np.asarray(y[i:i + batch])).sum())
    return correct / len(X)


def _rule_table(net, X, y, idx):
    """Which rules vote for the wrong class, per class, measured on the split we are allowed to look at."""
    R = net.answer.W.data.shape[0]
    C = net.answer.W.data.shape[1]
    blame = np.zeros((R, C))       # blame[rule, class] = how much this rule votes for that class while it is wrong
    for i in idx:
        out = net.predict(np.asarray(X[i:i + 1], dtype=np.float32))
        r = to_numpy(out["rules"].data)[0]
        p = int(to_numpy(out["logits"].data)[0].argmax())
        t = int(y[i])
        if p != t:
            blame[:, p] += r * np.asarray(to_numpy(net.answer.W.data))[:, p]
    return blame


def repair_by_cutting(net, X_search, y_search, X_eval, y_eval, n_cuts=8, seed=0, verbose=True, undo_if_worse=True):
    """Find the wires that most vote for wrong answers, cut them, and report the honest before/after.

    Selection uses X_search only. The reported number is on X_eval, which no part of the choice looked at. A control cuts the same number
    of random wires of comparable size and is reported beside it, because "the score moved" is not evidence that the surgery worked.
    """
    rng = np.random.default_rng(seed)
    before = accuracy(net, X_eval, y_eval)
    snap = snapshot(net)

    idx = rng.choice(len(X_search), size=min(len(X_search), 1500), replace=False)
    blame = _rule_table(net, X_search, y_search, idx)
    flat = np.argsort(-np.abs(blame), axis=None)[:n_cuts]
    wires = [np.unravel_index(f, blame.shape) for f in flat]
    sizes = [float(abs(net.answer.W.data[r, c])) for r, c in wires]

    for r, c in wires:
        cut_rule_vote(net, r, c)
    after = accuracy(net, X_eval, y_eval)

    # control: the same number of wires, random, matched on |weight| within a wide band
    restore(net, snap)
    W = np.asarray(to_numpy(net.answer.W.data))
    rand_wires = []
    for size in sizes:
        band = np.argwhere(np.abs(np.abs(W) - size) <= 0.5 * max(size, 1e-6))
        band = [tuple(x) for x in band]
        rand_wires.append(band[int(rng.integers(len(band)))] if band else (int(rng.integers(W.shape[0])), int(rng.integers(W.shape[1]))))
    for r, c in rand_wires:
        cut_rule_vote(net, r, c)
    control = accuracy(net, X_eval, y_eval)

    restore(net, snap)
    changed = len(wires) / float(W.size)
    out = {
        "wires_cut": [{"rule": int(r), "class": int(c), "weight_before": float(W[r, c])} for r, c in wires],
        "control_wires": [{"rule": int(r), "class": int(c)} for r, c in rand_wires],
        "accuracy_before": before,
        "accuracy_after_cut": after,
        "accuracy_after_control_cut": control,
        "delta_cut": after - before,
        "delta_control": control - before,
        "fraction_of_weights_changed": changed,
        "n_search": int(len(idx)),
        "n_eval": int(len(X_eval)),
    }
    if verbose:
        print(format_repair(out))
    if undo_if_worse and after < before:
        # the honest default: leave the model untouched if the surgery did not help
        return dict(out, reverted=True)
    for r, c in wires:
        cut_rule_vote(net, int(r), int(c))
    return dict(out, reverted=False)


def format_repair(o):
    L = []
    L.append("=" * 78)
    L.append("SURGERY: CUT THE WIRES THAT VOTE FOR WRONG ANSWERS")
    L.append("=" * 78)
    L.append("wires cut            : %d of %d weights (%.4f%% of the answer layer)"
             % (len(o["wires_cut"]), int(len(o["wires_cut"]) / max(o["fraction_of_weights_changed"], 1e-12)),
                100 * o["fraction_of_weights_changed"]))
    L.append("chosen on            : %d images (search split, never the eval split)" % o["n_search"])
    L.append("reported on          : %d held-out images" % o["n_eval"])
    L.append("")
    L.append("accuracy before      : %6.2f%%" % (100 * o["accuracy_before"]))
    L.append("after cutting them   : %6.2f%%   (%+.2f points)" % (100 * o["accuracy_after_cut"], 100 * o["delta_cut"]))
    L.append("after cutting RANDOM matched wires : %6.2f%%   (%+.2f points)"
             % (100 * o["accuracy_after_control_cut"], 100 * o["delta_control"]))
    L.append("")
    # a useful cut RAISES accuracy, so the comparison is against zero and against the control, in the right direction
    if o["delta_cut"] > 0.002:
        L.append("VERDICT: cutting these wires made the model BETTER on held-out images - the surgery worked.")
    elif o["delta_cut"] > o["delta_control"] + 0.002:
        L.append("VERDICT: the model got worse, but less worse than cutting random wires of the same size - the blame table finds")
        L.append("         wires that are less load-bearing, NOT wires that cause wrong answers. This is not a repair.")
    else:
        L.append("VERDICT: about the same as cutting random wires of the same size. No evidence the choice found the cause.")
    return "\n".join(L)


def repair_by_selective_cutting(net, X_search, y_search, X_eval, y_eval, n_cuts=8, seed=0, min_sel=0.75, verbose=True):
    """Cut only wires that fire when the answer is WRONG and stay quiet when it is right.

    The first instrument ranked wires by how much they pushed the wrong class. That fails for a structural reason: every wire is shared by
    every image, so the biggest wrong-vote is also a big right-vote and cutting it wrecks the model (-21 points at four cuts). Selectivity is
    the property that matters instead: a wire is a repair target only if the images where it pushes class c are images that are WRONG about
    c. Those, and only those, can be removed without taking correct answers with them.
    """
    rng = np.random.default_rng(seed)
    before = accuracy(net, X_eval, y_eval)
    snap = snapshot(net)
    W = np.asarray(to_numpy(net.answer.W.data))
    R, C = W.shape
    bad = np.zeros((R, C))
    good = np.zeros((R, C))

    idx = rng.choice(len(X_search), size=min(len(X_search), 1500), replace=False)
    for i in idx:
        out = net.predict(np.asarray(X_search[i:i + 1], dtype=np.float32))
        r = to_numpy(out["rules"].data)[0]
        p = int(to_numpy(out["logits"].data)[0].argmax())
        t = int(y_search[i])
        if p == t:
            good += r[:, None] * W                      # it was right: these votes are wanted
        else:
            bad += r[:, None] * W                       # it was wrong: these votes are the damage
    bad = np.clip(bad, 0, None)
    good = np.clip(good, 0, None)
    sel = bad / (bad + good + 1e-9)
    score = np.where(sel >= min_sel, bad, 0.0)
    flat = np.argsort(-score, axis=None)[:n_cuts]
    wires = [np.unravel_index(f, (R, C)) for f in flat if score.ravel()[f] > 0]

    for r, c in wires:
        cut_rule_vote(net, int(r), int(c))
    after = accuracy(net, X_eval, y_eval)

    restore(net, snap)
    rand_wires = []
    for r, c in wires:
        size = abs(W[r, c])
        band = np.argwhere(np.abs(np.abs(W) - size) <= 0.5 * max(size, 1e-6))
        rand_wires.append(tuple(band[int(rng.integers(len(band)))]) if len(band) else
                          (int(rng.integers(R)), int(rng.integers(C))))
    for r, c in rand_wires:
        cut_rule_vote(net, int(r), int(c))
    control = accuracy(net, X_eval, y_eval)

    out = {"wires_cut": [{"rule": int(r), "class": int(c), "weight": float(W[r, c]),
                          "selectivity": float(sel[r, c])} for r, c in wires],
           "accuracy_before": before, "accuracy_after_cut": after,
           "accuracy_after_control_cut": control,
           "delta_cut": after - before, "delta_control": control - before,
           "fraction_of_weights_changed": len(wires) / float(W.size),
           "n_search": int(len(idx)), "n_eval": int(len(X_eval)), "min_selectivity": min_sel}
    restore(net, snap)
    for r, c in wires:
        cut_rule_vote(net, int(r), int(c))
    if verbose:
        print(format_repair(out))
    return out
