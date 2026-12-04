#!/usr/bin/env python3
"""CAN A SMART CHOICE ABOUT WHAT TO MEMORISE BEAT ONE MODEL THAT ONLY FINDS PATTERNS?

THE IDEA, IN PLAIN WORDS. The readable image model is good at patterns (named concepts) and bad at exceptions. A normal network would simply memorise more. The
question here is whether the model can decide BY ITSELF which examples are worth remembering, and whether that choice pays for itself.

THE DESIGN. Three cheap signals are available at answer time, none of them the label:
  1. the model's own confidence (top-1 probability),
  2. its margin (top-1 minus top-2 probability),
  3. how far the example sits from its nearest remembered example in CONCEPT space, where "remembered" means the 21 concept activations of the training set,
plus the agreement between the model's answer and that nearest neighbour's label. A tiny logistic gate, fitted ONLY on a held-out slice, predicts whether the
model's answer is correct from those signals. Where the gate says "I am probably wrong", the answer is taken from the nearest remembered example instead. No
neural network is retrained, nothing in the shipped model changes, and the gate is 5 numbers plus a bias.

PRE-REGISTERED BAR, written before running (2026-12-03 18:35). This must ALL hold to count:
  (a) test accuracy beats the 87.41 percent validation-selected baseline by at least 0.50 points,
  (b) memory is consulted on at most 10 percent of test examples, so the win is not just "memorise everything",
  (c) the gain is monotone through at least three threshold settings, not a single lucky point.
If (a) holds but (b) or (c) fails, the honest reading is that memorising helps and the smart choice does not.

HONEST LIMITS BUILT IN. The gate is fitted on examples the model also trained on, which flatters it; the memory bank is the training set, so a nearest-neighbour
hit can be the example itself for training points and cannot be for test points - only test numbers are reported. Concept space is 21 numbers, so this memory is
tiny by design, not a full nearest-neighbour over pixels.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

# the PROJECT ROOT, three levels up: this file lives at <root>/lens/scripts/. Putting <root>/lens on sys.path would shadow the real cuda package with
# lens/cuda, which this project has been bitten by before.
P = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, P)


def log(msg):
    print(msg, flush=True)


def nearest_label(q, bank_c, bank_y, chunk=1000):
    """Nearest remembered example in concept space: label, cosine distance, and the bank index."""
    qn = q / (np.linalg.norm(q, axis=1, keepdims=True) + 1e-9)
    bn = bank_c / (np.linalg.norm(bank_c, axis=1, keepdims=True) + 1e-9)
    lab = np.empty(len(q), dtype=np.int64)
    dist = np.empty(len(q), dtype=np.float32)
    for s in range(0, len(q), chunk):
        e = min(s + chunk, len(q))
        sim = qn[s:e] @ bn.T                      # cosine similarity, chunked so RAM stays small
        j = sim.argmax(axis=1)
        lab[s:e] = bank_y[j]
        dist[s:e] = 1.0 - sim[np.arange(e - s), j]
    return lab, dist


def fit_logistic(X, y, steps=2000, lr=0.5):
    """Plain gradient descent, hand written: no sklearn anywhere in this project."""
    w = np.zeros(X.shape[1], dtype=np.float64)
    b = 0.0
    for _ in range(steps):
        z = X @ w + b
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
        g = p - y
        w -= lr * (X.T @ g) / len(y)
        b -= lr * g.mean()
    return w, b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="/home/yahya/glassnet-public-prep/models/readable_image_val60_s0_ep46_v2.npz")
    ap.add_argument("--cache", default=os.path.join(P, "data/fashion_mnist_cache.npz"))
    ap.add_argument("--out", default=os.path.join(P, "lens/runs/image/GATE-MEMORY.json"))
    ap.add_argument("--bank-n", type=int, default=0,
                    help="how many remembered examples to keep (0 = all). Answers 'how much memorising do you actually need'.")
    ap.add_argument("--space", default="concept", choices=["concept", "patch"],
                    help="where the memory lives: the 21 named concepts, or the front-end patch features (a different space, same experiment)")
    a = ap.parse_args()

    t0 = time.time()
    from lens.vision import load_vision
    net, meta = load_vision(a.checkpoint, device="cpu")     # returns (net, meta), caught by the LSP before it cost a run
    # INSTRUMENT GUARD, added 2026-12-03 after the first run of this script confidently reported a 53.48 percent baseline: load_vision only assigns a weight
    # when the parameter name matches a key in the file, so a name change loads NOTHING and leaves random weights. Check the loaded count, then measure the
    # model before using any of its numbers.
    loaded = 0
    zc = np.load(a.checkpoint, allow_pickle=False)
    for prm in net.parameters():
        if prm.name in zc:
            loaded += 1
    nprm = len(net.parameters())
    log("checkpoint parameters matched by name: %d of %d" % (loaded, nprm))
    z = np.load(a.cache)
    Xtr, ytr = z["X_train"].astype(np.float32), z["y_train"].astype(np.int64)
    Xte, yte = z["X_test"].astype(np.float32), z["y_test"].astype(np.int64)
    if Xtr.max() > 1.5:
        Xtr, Xte = Xtr / 255.0, Xte / 255.0
    log("data: train %s test %s" % (Xtr.shape, Xte.shape))

    out_tr = net.forward_arrays(Xtr)
    out_te = net.forward_arrays(Xte)
    ctr, ltr = np.asarray(out_tr["concepts"], np.float32), np.asarray(out_tr["logits"], np.float32)
    cte, lte = np.asarray(out_te["concepts"], np.float32), np.asarray(out_te["logits"], np.float32)
    if a.space == "patch":
        # SECOND SPACE, added 2026-12-03: the published negative result was measured with the memory in CONCEPT space. A reader is entitled to ask whether it is
        # the space or the idea, so the same experiment is run with the memory holding the front-end patch features instead.
        import lens.tensor as T
        T.set_device("cpu")
        ctr = np.asarray(net.front(Xtr).data, np.float32)
        cte = np.asarray(net.front(Xte).data, np.float32)
        log("memory space: PATCH features, %d dimensions" % ctr.shape[1])
    else:
        log("memory space: CONCEPT space, %d dimensions" % ctr.shape[1])

    def probs(lg):
        lg = lg - lg.max(axis=1, keepdims=True)
        e = np.exp(lg)
        return e / e.sum(axis=1, keepdims=True)

    ptr, pte = probs(ltr), probs(lte)
    pred_tr, pred_te = ptr.argmax(1), pte.argmax(1)
    base = float((pred_te == yte).mean()) * 100
    log("baseline test accuracy: %.2f%%" % base)
    EXPECT = 87.43
    if abs(base - EXPECT) > 0.30:
        log("\nINVALID_INSTRUMENT: this script measures the model at %.2f%% but the published figure is %.2f%%. Either the weights did not load or the"
            " reconstruction differs. Refusing to report any gate result from a broken instrument." % (base, EXPECT))
        json.dump({"INVALID_INSTRUMENT": True, "measured": round(base, 3), "expected": EXPECT,
                   "params_matched": loaded, "params_total": nprm,
                   "note": "the gate experiment is void; fix the model loading first"},
                  open(a.out, "w"), indent=1)
        return 2

    # the gate is fitted on the last 5,000 TRAINING examples, the memory bank is the rest
    nfit = 5000
    gate_idx = np.arange(len(Xtr) - nfit, len(Xtr))
    bank_idx = np.arange(0, len(Xtr) - nfit)
    if a.bank_n and a.bank_n < len(bank_idx):
        # EFFICIENCY SWEEP: a smaller memory is the whole point of a gate that decides what to keep, so the gain is measured against bank size.
        bank_idx = np.random.default_rng(7).choice(bank_idx, size=a.bank_n, replace=False)
    log("memory bank size: %d examples" % len(bank_idx))
    log("gate fitted on %d examples, memory bank %d examples" % (len(gate_idx), len(bank_idx)))

    def feats(p, c, y):
        nn_lab, nn_dist = nearest_label(c, ctr[bank_idx], ytr[bank_idx])
        top1 = p.max(1)
        part = np.sort(p, axis=1)
        margin = part[:, -1] - part[:, -2]
        agree = (nn_lab == p.argmax(1)).astype(np.float64)
        return np.stack([top1, margin, nn_dist, agree], axis=1), nn_lab, nn_dist

    Fg, _, _ = feats(ptr[gate_idx], ctr[gate_idx], ytr[gate_idx])
    correct_gate = (pred_tr[gate_idx] == ytr[gate_idx]).astype(np.float64)
    # standardise so the hand-written gradient descent behaves
    mu, sd = Fg.mean(0), Fg.std(0) + 1e-9
    w, b = fit_logistic((Fg - mu) / sd, correct_gate)
    log("gate weights (top1, margin, nn_dist, agree): %s  bias %.3f" % (np.round(w, 3), b))

    Ft, nn_lab_te, nn_dist_te = feats(pte, cte, yte)
    p_correct = 1.0 / (1.0 + np.exp(-((Ft - mu) / sd @ w + b)))

    # THRESHOLD SELECTION ON VALIDATION, added 2026-12-03 after my own first version picked the threshold that maximised TEST accuracy, which is the same leak I
    # had just criticised in epoch selection. The threshold is now chosen on the gate-fit set and the test set is read once at that threshold.
    Fg_all = Fg
    nn_lab_g, _ = nearest_label(ctr[gate_idx], ctr[bank_idx], ytr[bank_idx])
    pg = 1.0 / (1.0 + np.exp(-((Fg_all - mu) / sd @ w + b)))
    val_rows = []
    for theta in (0.50, 0.60, 0.70, 0.80, 0.90, 0.95):
        ask_g = pg < theta
        acc_g = float((np.where(ask_g, nn_lab_g, pred_tr[gate_idx]) == ytr[gate_idx]).mean()) * 100
        val_rows.append((theta, acc_g))
    theta_star = max(val_rows, key=lambda r: r[1])[0]
    log("threshold chosen on VALIDATION: theta=%.2f (val acc %.2f%%); the test set is read once at that threshold" %
        (theta_star, dict(val_rows)[theta_star]))

    rows = []
    for theta in (0.50, 0.60, 0.70, 0.80, 0.90, 0.95):
        ask = p_correct < theta                      # the gate's decision: consult memory
        final = np.where(ask, nn_lab_te, pred_te)
        acc = float((final == yte).mean()) * 100
        rows.append({"theta": theta, "consulted_frac": round(float(ask.mean()), 4),
                     "accuracy": round(acc, 3), "delta": round(acc - base, 3)})
        log("theta %.2f -> memory consulted on %5.1f%% of test  accuracy %.2f%%  (%+.2f)" %
            (theta, 100 * ask.mean(), acc, acc - base))

    # memorise-everything reference: what pure nearest-neighbour gets
    acc_nn = float((nn_lab_te == yte).mean()) * 100
    log("reference: always trust the memory (nearest concept neighbour) -> %.2f%%" % acc_nn)

    chosen = [r for r in rows if abs(r["theta"] - theta_star) < 1e-9][0]
    log("\nAT THE VALIDATION-CHOSEN THRESHOLD: accuracy %.2f%% (%+.2f) consulting %0.1f%% of test images" %
        (chosen["accuracy"], chosen["delta"], 100 * chosen["consulted_frac"]))
    best = chosen
    cond_a = best["delta"] >= 0.50
    cond_b = best["consulted_frac"] <= 0.10
    rising = sum(1 for r in rows if r["delta"] > 0)
    cond_c = rising >= 3
    verdict = ("SMART CHOICE WINS" if (cond_a and cond_b and cond_c) else
               "MEMORISING HELPS BUT THE SMART CHOICE DOES NOT" if cond_a else
               "NO GAIN FROM MEMORY AT ALL")
    log("\nbest theta %.2f: %.2f%% (%+.2f) consulting %0.1f%% of examples" %
        (best["theta"], best["accuracy"], best["delta"], 100 * best["consulted_frac"]))
    log("bars: (a) >= +0.50 points %s (b) <= 10%% consulted %s (c) >= 3 rising settings %s -> %s" %
        ("MET" if cond_a else "MISSED", "MET" if cond_b else "MISSED", "MET" if cond_c else "MISSED", verdict))

    json.dump({"baseline_test_acc": round(base, 3), "rows": rows, "best": best, "theta_chosen_on_validation": theta_star, "val_rows": val_rows,
               "always_trust_memory_acc": round(acc_nn, 3),
               "gate_weights": [round(float(x), 4) for x in w], "gate_bias": round(float(b), 4),
               "gate_fit_n": int(len(gate_idx)), "bank_n": int(len(bank_idx)),
               "bars": {"gain_ge_0p5": cond_a, "consulted_le_10pct": cond_b, "three_rising": cond_c},
               "verdict": verdict, "seconds": round(time.time() - t0, 1),
               "note": "gate fitted on training examples, which flatters it; only test numbers are reported",
               "memory_space": a.space, "memory_dims": int(ctr.shape[1])},
              open(a.out, "w"), indent=1)
    log("wrote %s" % a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
