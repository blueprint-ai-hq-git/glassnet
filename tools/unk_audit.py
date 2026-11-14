#!/usr/bin/env python3
"""Is the headline accuracy propped up by <unk>? (follow-up to docs/history/FAILURE-ATTRIBUTION.md)

That attribution found <unk> to be the single most frequent TARGET (n=764) and the model scores 56.41% on it. If a large
share of the 29.34% is "correctly guessing that a token is unknown", the headline number overstates real token
prediction, and the data mix - not the architecture - is the first thing to fix.

Everything is recomputed from the checkpoint, not taken from any log: overall accuracy, accuracy with <unk> targets
excluded, how often the model PREDICTS <unk>, and how often a <unk> prediction is right.

PREDICTIONS, WRITTEN BEFORE RUNNING (exposure_d1024_e9_s0_best, 20,000 held-out windows, assistant-masked positions):
  P1  excluding <unk> targets LOWERS accuracy by at least 0.5 points (because <unk> targets are scored well above
      average at 56.41%);
  P2  the model PREDICTS <unk> on at least 10% of all positions (over-predicting it, not just meeting demand);
  P3  of the positions where it predicts <unk>, fewer than 60% are right - i.e. it is over-eager with <unk>.
FALSIFIER: if <unk> predictions are under 2% of positions AND excluding <unk> targets moves accuracy by less than 0.3
points, then <unk> is not distorting the headline and the next lever stays the generative path only.
Usage: python3 tools/unk_audit.py --ckpt lens/runs/chat/exposure_d1024_e9_s0_best.npz --windows 20000
"""
import argparse, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "lens", "scripts"))
sys.path.insert(0, os.path.join(ROOT, "tools"))
os.environ.setdefault("CHAT_DATA_DIR", os.path.join(ROOT, "data", "chat", "prepared_mix_ctrl_honest"))

import chat_data
import lens
from confidence_audit import build_is_asst

UNK = 0   # id 0 is <unk> in vocab_v12000.json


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
        sys.exit("split/corpus mismatch: refusing to measure on the wrong corpus")
    is_asst = build_is_asst(ids, bounds, vocab)
    Xva, Yva, Sva = chat_data.make_windows(ids, bounds, split, a.window, which=1, max_windows=a.windows, return_index=True)
    mask = is_asst[np.asarray(Sva) + a.window]

    preds, ys = [], []
    for s in range(0, len(Xva), 500):
        idx = np.arange(s, min(s + 500, len(Xva)))
        w = mask[idx]
        if not w.any():
            continue
        lg = np.asarray(net.forward_arrays(Xva[idx])["logits"])
        preds.append(lg.argmax(axis=1)[w]); ys.append(Yva[idx][w])
    pred = np.concatenate(preds); y = np.concatenate(ys)
    cor = pred == y

    acc = cor.mean()
    tgt_unk = y == UNK
    pred_unk = pred == UNK
    acc_no_unk = cor[~tgt_unk].mean()
    print("checkpoint %s" % a.ckpt)
    print("scored %d assistant-masked held-out positions\n" % len(y))
    print("overall accuracy                    %.2f%%" % (100*acc))
    print("accuracy, <unk> TARGETS excluded    %.2f%%   (n=%d, %.2f%% of positions are <unk> targets)"
          % (100*acc_no_unk, int((~tgt_unk).sum()), 100*tgt_unk.mean()))
    print("positions where model PREDICTS <unk %.2f%%   (n=%d)" % (100*pred_unk.mean(), int(pred_unk.sum())))
    if pred_unk.sum():
        print("  of those, correct                 %.2f%%" % (100*cor[pred_unk].mean()))
        print("  of those, the target was <unk>    %.2f%%" % (100*tgt_unk[pred_unk].mean()))
    print("\naccuracy on <unk> targets           %.2f%%   (n=%d)" % (100*cor[tgt_unk].mean(), int(tgt_unk.sum())))
    d1 = 100*(acc_no_unk - acc)
    print("\nP1 excluding <unk> targets lowers accuracy by >= 0.5 pt -> %s (%+.2f)" % ("HOLDS" if d1 <= -0.5 else "FAILED", d1))
    print("P2 model predicts <unk> on >= 10%% of positions          -> %s (%.2f%%)" % ("HOLDS" if 100*pred_unk.mean() >= 10 else "FAILED", 100*pred_unk.mean()))
    ok = (100*cor[pred_unk].mean()) if pred_unk.sum() else 100.0
    print("P3 < 60%% of <unk> predictions are right                 -> %s (%.2f%%)" % ("HOLDS" if ok < 60 else "FAILED", ok))


if __name__ == "__main__":
    main()
