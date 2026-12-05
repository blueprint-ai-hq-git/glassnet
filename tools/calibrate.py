#!/usr/bin/env python3
"""Can ONE number fix the model's 14-point over-confidence? (his item 6, second pass - the fix, not the diagnosis)

The audit (docs/history/CONFIDENCE-AUDIT.md) measured accuracy 29.34% against mean confidence 43.02% - the model is
over-confident by 13.68 points, ECE 0.1368. Over-confidence of that shape usually comes from logits being scaled too
large, and a single temperature T (divide every logit by T, renormalise) can correct it WITHOUT changing any prediction:
dividing by any positive T leaves the argmax untouched, so accuracy and AUC cannot move. That is the whole point - it is
a free fix if it works, and if it does not work the inflation is not a scaling problem.

HONEST SPLIT: fit T on the FIRST HALF of held-out windows, report ECE/accuracy on the SECOND HALF. Fitting and scoring on
the same positions would manufacture a good-looking number.

PREDICTIONS, WRITTEN BEFORE RUNNING (exposure_d1024_e9_s0_best, 20,000 windows, half fit / half test):
  P1  fitted T > 1.0 (the model's logits are too sharp, so they need dividing down);
  P2  ECE on the test half falls below 0.05, from the 0.1368 measured on all windows;
  P3  accuracy on the test half is EXACTLY unchanged (temperature cannot move an argmax) - a check that the tool is honest;
  P4  AUC on the test half is unchanged to 4 decimals for the same reason.
FALSIFIER: if the best T is within 5% of 1.0, or test ECE stays above 0.10, the over-confidence is NOT a scaling problem
and needs a different cause (label smoothing, the tied answer head, or the concept layer) - and item 6's fix changes.
Usage: python3 tools/calibrate.py --ckpt lens/runs/chat/exposure_d1024_e9_s0_best.npz --windows 20000
"""
import argparse, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "lens", "scripts"))
sys.path.insert(0, os.path.join(ROOT, "tools"))          # build_is_asst / auc live in confidence_audit.py
os.environ.setdefault("CHAT_DATA_DIR", os.path.join(ROOT, "data", "chat", "prepared_mix_ctrl_honest"))

import chat_data
import lens
from confidence_audit import build_is_asst, auc


def softmax(logits):
    z = logits - logits.max(axis=1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(axis=1, keepdims=True)


def ece(conf, correct, bins=10):
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = 0.0
    for b in range(bins):
        lo, hi = edges[b], edges[b + 1]
        sel = (conf >= lo) & (conf < hi) if b < bins - 1 else (conf >= lo) & (conf <= hi)
        if sel.sum() == 0:
            continue
        total += (sel.sum() / len(conf)) * abs(conf[sel].mean() - correct[sel].mean())
    return total


def nll(logits, y, T):
    p = softmax(logits / T)
    return float(-np.log(p[np.arange(len(y)), y] + 1e-12).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="lens/runs/chat/exposure_d1024_e9_s0_best.npz")
    ap.add_argument("--windows", type=int, default=20000)
    ap.add_argument("--window", type=int, default=32)
    ap.add_argument("--device", default="gpu")
    a = ap.parse_args()

    net = lens.load(a.ckpt, device=a.device)
    d = chat_data.build()
    ids, vocab, bounds = d["ids"], d["vocab"], d["bounds"]
    split = np.asarray(np.load(os.path.join(os.environ["CHAT_DATA_DIR"], "split_matched_v1.npy")))
    if len(split) != len(bounds) - 1:
        sys.exit("split/corpus mismatch: refusing to fit a temperature on the wrong corpus")
    is_asst = build_is_asst(ids, bounds, vocab)
    Xva, Yva, Sva = chat_data.make_windows(ids, bounds, split, a.window, which=1, max_windows=a.windows, return_index=True)
    mask = is_asst[np.asarray(Sva) + a.window]

    logits, labels, pos = [], [], []
    for s in range(0, len(Xva), 500):
        idx = np.arange(s, min(s + 500, len(Xva)))
        w = mask[idx]
        if not w.any():
            continue
        lg = np.asarray(net.forward_arrays(Xva[idx])["logits"])
        logits.append(lg[w]); labels.append(Yva[idx][w]); pos.append(idx[w])
    logits = np.concatenate(logits); labels = np.concatenate(labels); pos = np.concatenate(pos)
    order = np.argsort(pos)                      # keep the SPLIT chronological, not by which batch happened first
    logits, labels = logits[order], labels[order]
    half = len(labels) // 2
    fit_l, fit_y = logits[:half], labels[:half]
    tst_l, tst_y = logits[half:], labels[half:]

    grid = np.exp(np.linspace(np.log(0.25), np.log(8.0), 141))
    losses = [nll(fit_l, fit_y, T) for T in grid]
    T = float(grid[int(np.argmin(losses))])

    def report(tag, lg, y):
        p = softmax(lg)
        conf = p.max(axis=1); pred = p.argmax(axis=1); cor = (pred == y).astype(np.int64)
        return tag, cor.mean(), conf.mean(), ece(conf, cor), auc(conf, cor)

    rows = [report("BEFORE (T=1)", tst_l, tst_y), report("AFTER  (T=%.3f)" % T, tst_l / T, tst_y)]
    print("checkpoint %s" % a.ckpt)
    print("positions: %d fit, %d test (chronological halves)" % (half, len(labels) - half))
    print("fitted temperature: %.4f  (fit-half NLL %.5f -> %.5f)" % (T, losses[np.argmin(np.abs(grid-1.0))], min(losses)))
    print("\n%-16s %9s %11s %8s %8s" % ("", "accuracy", "mean conf", "ECE", "AUC"))
    for tag, acc, mc, e, au in rows:
        print("%-16s %8.2f%% %10.2f%% %8.4f %8.4f" % (tag, 100*acc, 100*mc, e, au))
    acc_b, ece_b, auc_b = rows[0][1], rows[0][3], rows[0][4]
    acc_a, ece_a, auc_a = rows[1][1], rows[1][3], rows[1][4]
    print("\nP1 T > 1.0                     -> %s (%.4f)" % ("HOLDS" if T > 1.0 else "FAILED", T))
    print("P2 test ECE < 0.05             -> %s (%.4f -> %.4f)" % ("HOLDS" if ece_a < 0.05 else "FAILED", ece_b, ece_a))
    print("P3 accuracy EXACTLY unchanged  -> %s (%.4f -> %.4f)" % ("HOLDS" if acc_a == acc_b else "FAILED", acc_b, acc_a))
    print("P4 AUC unchanged to 4dp        -> %s (%.4f -> %.4f)" % ("HOLDS" if round(auc_a,4) == round(auc_b,4) else "FAILED", auc_b, auc_a))


if __name__ == "__main__":
    main()
