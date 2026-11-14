#!/usr/bin/env python3
"""Is the model's confidence meaningful, or is it just loud? (HIS ITEM 6, first measurement)

He asked: "why the hell is the model confident - check how it gets all of that power". Before explaining WHY, measure
whether the confidence carries any information at all. Two numbers, both computed only from held-out windows and the
checkpoint's own logits:

  ECE  (expected calibration error): bin predictions by confidence, compare mean confidence against actual accuracy in
       each bin. 0.00 means "when it says 80% it is right 80% of the time"; 0.30 means the confidence is decorative.
  AUC  (confidence -> correctness): does a more confident prediction tend to be a correct one? 0.50 means confidence
       tells you nothing about correctness; 1.00 means it ranks perfectly.

IMPLEMENTED FROM SCRATCH: no sklearn. AUC by rank, ECE by 10 equal-width bins.

PREDICTIONS, WRITTEN BEFORE RUNNING (on exposure_d1024_e9_s0_best.npz, 20,000 held-out windows, assistant-masked positions):
  P1  ECE > 0.15. The model should be badly over-confident, because it is trained with a tied-answer head on 12,002
      classes and its held-out accuracy is ~29% - a uniform-ish 12k-way problem where a 30%-accurate model that says
      "90%" is the standard failure.
  P2  AUC(confidence -> correctness) >= 0.65: over-confident or not, confidence should still rank correct above
      incorrect better than chance, because that is the easy part.
  P3  mean confidence of WRONG predictions > 0.5: most wrong answers will be confidently wrong, not unsure.
FALSIFIER for P1: if ECE <= 0.05 the model is genuinely well calibrated and item 6's framing ("why is it so confident")
is wrong - the interesting question would then be why it is under-confident instead, and this tool's next step changes.
Usage: python3 tools/confidence_audit.py --ckpt lens/runs/chat/d1024_e9_s0_best.npz --windows 20000
"""
import argparse, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)
# ONLY lens/scripts, exactly like train_chat.py: putting ROOT/lens on the path makes the folder lens/cuda shadow the
# real `cuda` package and CuPy dies. See lens/scripts/fix_syspath_shadow.py.
sys.path.insert(0, os.path.join(ROOT, "lens", "scripts"))
os.environ.setdefault("CHAT_DATA_DIR", os.path.join(ROOT, "data", "chat", "prepared_mix_ctrl_honest"))

import chat_data
import lens


def build_is_asst(ids, bounds, vocab):
    """Same mask construction as lens/scripts/train_chat.py:637-686."""
    is_asst = np.zeros(len(ids), dtype=bool)
    in_asst = False
    for j in range(len(bounds) - 1):
        a0, b0 = bounds[j], bounds[j + 1]
        toks = [vocab[i] for i in ids[a0:b0]]
        k = 0
        while k < len(toks):
            low = toks[k].lower()
            if low == "<|im_start|>" and k + 1 < len(toks):
                in_asst = toks[k + 1].lower() == "assistant"; k += 2; continue
            if low == "<|im_end|>":
                k += 1; continue
            if low == "assistant" and k + 1 < len(toks) and toks[k + 1] == ":":
                in_asst = True; k += 2; continue
            if low == "human" and k + 1 < len(toks) and toks[k + 1] == ":":
                in_asst = False; k += 2; continue
            if in_asst:
                is_asst[a0 + k] = True
            k += 1
    return is_asst


def auc(scores, labels):
    """Rank-based AUC, from scratch. labels: 1 = correct."""
    order = np.argsort(scores, kind="mergesort")
    s = scores[order]; l = labels[order]
    ranks = np.empty(len(s), dtype=np.float64)
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[i:j + 1] = 0.5 * (i + j) + 1.0
        i = j + 1
    n1 = float(l.sum()); n0 = float(len(l) - n1)
    if n1 == 0 or n0 == 0:
        return float("nan")
    return (ranks[l == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="lens/runs/chat/exposure_d1024_e9_s0_best.npz")
    ap.add_argument("--windows", type=int, default=20000)
    ap.add_argument("--window", type=int, default=32)
    ap.add_argument("--device", default="gpu")
    ap.add_argument("--bins", type=int, default=10)
    a = ap.parse_args()

    net = lens.load(a.ckpt, device=a.device)
    d = chat_data.build()
    ids, vocab, bounds = d["ids"], d["vocab"], d["bounds"]
    split = np.asarray(np.load(os.path.join(os.environ["CHAT_DATA_DIR"], "split_matched_v1.npy")))
    if len(split) != len(bounds) - 1:
        sys.exit("split/corpus mismatch: refusing to measure on the wrong corpus")
    is_asst = build_is_asst(ids, bounds, vocab)
    Xva, Yva, Sva = chat_data.make_windows(ids, bounds, split, a.window, which=1, max_windows=a.windows, return_index=True)
    mask = is_asst[np.asarray(Sva) + a.window]

    conf, correct = [], []
    for s in range(0, len(Xva), 500):
        idx = np.arange(s, min(s + 500, len(Xva)))
        w = mask[idx]
        if not w.any():
            continue
        lg = net.forward_arrays(Xva[idx])["logits"]
        z = lg - lg.max(axis=1, keepdims=True)
        p = np.exp(z); p /= p.sum(axis=1, keepdims=True)
        top = p.argmax(axis=1)
        conf.append(p[np.arange(len(idx)), top][w])
        correct.append((top == Yva[idx])[w])
    conf = np.concatenate(conf); correct = np.concatenate(correct).astype(np.int64)
    acc = correct.mean(); mconf = conf.mean()

    edges = np.linspace(0.0, 1.0, a.bins + 1)
    ece = 0.0
    rows = []
    for b in range(a.bins):
        lo, hi = edges[b], edges[b + 1]
        sel = (conf >= lo) & (conf < hi) if b < a.bins - 1 else (conf >= lo) & (conf <= hi)
        if sel.sum() == 0:
            continue
        gap = abs(conf[sel].mean() - correct[sel].mean())
        ece += (sel.sum() / len(conf)) * gap
        rows.append((lo, hi, int(sel.sum()), 100 * conf[sel].mean(), 100 * correct[sel].mean()))

    print("checkpoint: %s" % a.ckpt)
    print("scored %d assistant-masked held-out positions from %d windows" % (len(conf), len(Xva)))
    print("accuracy %.2f%%   mean confidence %.2f%%   gap %+.2f points"
          % (100 * acc, 100 * mconf, 100 * (mconf - acc)))
    print("ECE (expected calibration error): %.4f" % ece)
    print("AUC (confidence -> correctness):  %.4f" % auc(conf, correct))
    print("\nconfidence bin        n      mean conf   actual acc")
    for lo, hi, n, mc, ac in rows:
        print("  %.2f - %.2f  %8d     %6.2f%%     %6.2f%%" % (lo, hi, n, mc, ac))
    wr = conf[correct == 0]
    print("\nwrong predictions: n=%d  mean confidence %.2f%%" % (len(wr), 100 * wr.mean()))
    print("\nP1 ECE > 0.15            -> %s (%.4f)" % ("HOLDS" if ece > 0.15 else "FAILED", ece))
    aucv = auc(conf, correct)
    print("P2 AUC >= 0.65           -> %s (%.4f)" % ("HOLDS" if aucv >= 0.65 else "FAILED", aucv))
    print("P3 wrong-conf > 50%%      -> %s (%.2f%%)" % ("HOLDS" if 100 * wr.mean() > 50 else "FAILED", 100 * wr.mean()))


if __name__ == "__main__":
    main()
