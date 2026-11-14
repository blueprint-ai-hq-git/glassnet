#!/usr/bin/env python3
"""WHERE is the model's 29% going? A failure attribution on held-out positions (LOOK INSIDE FIRST).

Standing rule in lens/runs/PLAN.txt: do not tune blindly - look inside, attribute behaviour to a path, write the
prediction first, let the measurement contradict it. The model scores ~29% by position on our own chat task. The
question this answers is which KIND of position it gets right, because that decides the next lever:

  * is it mostly a COPIER - right when the answer is already in the window, lost when it is not?
  * or is it doing something generative that fails evenly everywhere?

For every assistant-masked held-out position it records three facts, all computed locally:
  1. did the model get it right,
  2. was the TARGET token present anywhere in the input window (i.e. copyable),
  3. was the model's own prediction a token from the window (i.e. did it copy).

PREDICTIONS, WRITTEN BEFORE RUNNING (exposure_d1024_e9_s0_best, 20,000 held-out windows, assistant-masked positions):
  P1  accuracy on targets that ARE in the window is at least 2x the accuracy on targets that are NOT;
  P2  at least 60% of correct predictions are tokens copied from the window;
  P3  the 200 most frequent target tokens cover >= 50% of positions and beat overall accuracy.
FALSIFIER: if accuracy on in-window targets is within 20% (relative) of out-of-window targets, then copying is not the
main mechanism and the next lever is not the copy path - the attribution would then point somewhere else and this tool's
next output decides where.
Usage: python3 tools/failure_attribution.py --ckpt lens/runs/chat/exposure_d1024_e9_s0_best.npz --windows 20000
"""
import argparse, os, sys
from collections import Counter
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
        sys.exit("split/corpus mismatch: refusing to attribute on the wrong corpus")
    is_asst = build_is_asst(ids, bounds, vocab)
    Xva, Yva, Sva = chat_data.make_windows(ids, bounds, split, a.window, which=1, max_windows=a.windows, return_index=True)
    mask = is_asst[np.asarray(Sva) + a.window]

    in_win_true = []      # target present in window
    in_win_pred = []      # prediction present in window
    correct = []
    targets = []
    for s in range(0, len(Xva), 500):
        idx = np.arange(s, min(s + 500, len(Xva)))
        w = mask[idx]
        if not w.any():
            continue
        X = Xva[idx]
        lg = np.asarray(net.forward_arrays(X)["logits"])
        pred = lg.argmax(axis=1)
        y = Yva[idx]
        tgt_in = np.array([y[i] in set(int(t) for t in X[i]) for i in range(len(idx))])
        prd_in = np.array([pred[i] in set(int(t) for t in X[i]) for i in range(len(idx))])
        in_win_true.append(tgt_in[w]); in_win_pred.append(prd_in[w])
        correct.append((pred == y)[w]); targets.append(y[w])
    tgt_in = np.concatenate(in_win_true); prd_in = np.concatenate(in_win_pred)
    cor = np.concatenate(correct); tg = np.concatenate(targets)

    acc = cor.mean()
    n_in, n_out = int(tgt_in.sum()), int((~tgt_in).sum())
    acc_in = cor[tgt_in].mean() if n_in else float("nan")
    acc_out = cor[~tgt_in].mean() if n_out else float("nan")
    copy_share = prd_in[cor].mean() if cor.sum() else float("nan")

    print("checkpoint %s" % a.ckpt)
    print("scored %d assistant-masked held-out positions from %d windows\n" % (len(cor), len(Xva)))
    print("overall accuracy                 %.2f%%" % (100 * acc))
    print("target IS in the input window    %.2f%%  (n=%d, %.1f%% of positions)" % (100 * acc_in, n_in, 100 * n_in / len(cor)))
    print("target is NOT in the window      %.2f%%  (n=%d, %.1f%% of positions)" % (100 * acc_out, n_out, 100 * n_out / len(cor)))
    print("predictions copied from window   %.2f%% of all predictions, %.2f%% of CORRECT ones"
          % (100 * prd_in.mean(), 100 * copy_share))

    cnt = Counter(tg.tolist())
    top = [t for t, _ in cnt.most_common(200)]
    sel = np.isin(tg, top)
    print("\ntop-200 target tokens cover %.1f%% of positions, accuracy on them %.2f%%" % (100 * sel.mean(), 100 * cor[sel].mean()))
    print("\nmost frequent targets, with accuracy:")
    for t, c in cnt.most_common(12):
        m = tg == t
        word = vocab[t] if t < len(vocab) else str(t)
        print("  %-18s n=%-6d accuracy %5.2f%%" % (repr(word)[:18], c, 100 * cor[m].mean()))

    ratio = acc_in / acc_out if acc_out and acc_out == acc_out and acc_out > 0 else float("nan")
    print("\nP1 in-window accuracy >= 2x out-of-window -> %s (%.2fx)" % ("HOLDS" if ratio >= 2.0 else "FAILED", ratio))
    print("P2 >= 60%% of correct predictions are copies -> %s (%.1f%%)" % ("HOLDS" if 100 * copy_share >= 60 else "FAILED", 100 * copy_share))
    print("P3 top-200 tokens >= 50%% of positions and above overall accuracy -> %s (%.1f%%, %.2f%% vs %.2f%%)"
          % ("HOLDS" if (sel.mean() >= 0.5 and cor[sel].mean() > acc) else "FAILED", 100 * sel.mean(), 100 * cor[sel].mean(), 100 * acc))


if __name__ == "__main__":
    main()
