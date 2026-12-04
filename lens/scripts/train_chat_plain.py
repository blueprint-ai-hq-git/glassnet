#!/usr/bin/env python3
"""The missing control: an ordinary network on the chat corpus, at matched parameter count.

WHY THIS EXISTS (2026-12-04). Every "readable beats plain" claim in this project is about the IMAGE
model, because that is the only place where a matched plain control was ever trained. On text, the two
existing arms differ only in the OPTIMISER - both are the readable architecture - so the text-side
architecture claim has never been tested. This trains the thing it must be tested against: no named
concept layer, no rule layer, no explanation surface. Just

    token embedding -> flatten the whole window -> ReLU hidden layer -> next-token logits

trained with plain gradient descent on the same corpus, the same windows, the same assistant-only
masked loss, the same epochs, at a parameter count matched to the readable model (~2.2M).

WHAT IT IS FOR. If the readable model beats this at matched size, the concept layer is earning its
keep on text rather than merely being readable. If it does not, that is the honest headline and this
file is the reason we will know.

HONESTY NOTES
  * The masked loss uses the SAME extraction as the readable trainer (lens/asst_mask.py), which
    reproduces the trainer's own assistant-target count exactly.
  * Accuracy is reported BOTH ways: every target position, and assistant positions only. The published
    chat figure is the assistant one, so both are printed and labelled.
  * Architecture and flags travel in the checkpoint, so it can be rebuilt from the file alone.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "lens"))
sys.path.insert(0, os.path.join(ROOT, "lens", "scripts"))


class PlainNet:
    """emb -> flatten(window) -> ReLU -> logits. No concepts, no rules, no explanation."""

    def __init__(self, vocab, d, window, hidden, seed=0, device="cpu"):
        from lens import tensor as T
        from lens.model import Dense
        T.set_device(device)
        self.T = T
        self.V, self.D, self.W, self.H = vocab, d, window, hidden
        self.device = device
        rng = np.random.default_rng(seed)
        from lens import backend
        self.emb = T.Tensor(backend.to_dev((rng.standard_normal((vocab, d)) * 0.02).astype(np.float32)),
                            requires_grad=True, name="emb")
        self.h1 = Dense(d * window, hidden, rng, name="hidden")
        self.out = Dense(hidden, vocab, rng, name="answer")

    def forward(self, X):
        T = self.T
        flat = T.embedding(self.emb, np.asarray(X), self.W, self.D)
        h = T.relu(self.h1(flat))
        return self.out(h)

    def loss(self, X, Y, weights=None):
        return self.T.softmax_ce(self.forward(X), np.asarray(Y), sample_weights=weights)

    def parameters(self):
        return [self.emb] + self.h1.parameters() + self.out.parameters()

    def n_params(self):
        return int(sum(p.data.size for p in self.parameters()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, default=32, help="embedding width")
    ap.add_argument("--hidden", type=int, default=240)
    ap.add_argument("--window", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=0.3)
    ap.add_argument("--lr-decay", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-windows", type=int, default=400000)
    ap.add_argument("--val-windows", type=int, default=20000)
    ap.add_argument("--smoke", type=int, default=0, help="train on this many windows for a code check only")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "chat", "prepared_bpe"))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    import chat_data as cd
    from asst_mask import build_assistant_mask

    ids = np.asarray(np.load(os.path.join(a.data, "ids_v12000.npy"), mmap_mode="r"))
    bounds = np.load(os.path.join(a.data, "bounds_v12000.npy"))
    split = np.load(os.path.join(a.data, "split_v12000.npy"))
    vocab_list = json.load(open(os.path.join(a.data, "vocab_v12000.json")))
    V = len(vocab_list)

    cap = a.smoke if a.smoke else a.max_windows
    Xtr, Ytr, Str = cd.make_windows(ids, bounds, split, a.window, which=0,
                                    return_index=True, max_windows=cap)
    Xva, Yva, Sva = cd.make_windows(ids, bounds, split, a.window, which=1,
                                    return_index=True, max_windows=a.val_windows)
    is_asst, _ = build_assistant_mask(ids, bounds, vocab_list)
    Wtr = is_asst[np.asarray(Str) + a.window].astype(np.float32)
    Wva = is_asst[np.asarray(Sva) + a.window]
    print("corpus %d tokens | train %d windows | val %d windows | assistant %.2f%% of train targets"
          % (len(ids), len(Xtr), len(Xva), 100.0 * Wtr.mean()))

    net = PlainNet(V, a.d, a.window, a.hidden, seed=a.seed, device=a.device)
    npar = net.n_params()
    print("PLAIN NET: %d params  (emb %d x %d -> flatten %d -> hidden %d -> %d)"
          % (npar, V, a.d, a.d * a.window, a.hidden, V))

    tag = a.out or ("plain_s%d" % a.seed)
    outdir = os.path.join(ROOT, "lens", "runs", "chat")
    hist_path = os.path.join(outdir, "%s_history.jsonl" % tag)
    if a.smoke:
        hist_path = os.path.join(outdir, "%s_SMOKE_history.jsonl" % tag)
    open(hist_path, "w").close()

    T = net.T
    rng = np.random.default_rng(a.seed + 1234)
    lr = a.lr
    for ep in range(1, a.epochs + 1):
        t0 = time.perf_counter()
        order = rng.permutation(len(Xtr))
        tot = 0.0
        seen = 0
        correct = 0
        for i in range(0, len(order), a.batch):
            idx = order[i:i + a.batch]
            l = net.loss(Xtr[idx], Ytr[idx], weights=Wtr[idx])
            l.backward()
            for p in net.parameters():
                if p.grad is not None:
                    p.data = p.data - lr * p.grad
                    p.grad = None
            tot += float(l.data) * len(idx)
            seen += len(idx)
            lg = np.asarray(net.forward(Xtr[idx]).data)
            correct += int((lg.argmax(axis=1) == np.asarray(Ytr[idx])).sum())
        acc_ce = 0.0
        acc_n = 0
        acc_correct = 0
        npred = 0
        npred_correct = 0
        for i in range(0, len(Xva), 256):
            lg = np.asarray(net.forward(Xva[i:i + 256]).data)
            yb = np.asarray(Yva[i:i + 256])
            m = Wva[i:i + 256]
            mz = lg.max(axis=1, keepdims=True)
            lz = lg - mz
            logp = lz - np.log(np.exp(lz).sum(axis=1, keepdims=True))
            acc_ce += float(-logp[np.arange(len(yb)), yb].sum())
            acc_n += len(yb)
            pred = lg.argmax(axis=1)
            npred_correct += int((pred == yb).sum())
            npred += len(yb)
            acc_correct += int(((pred == yb) & m).sum())
            acc_n_m = None
            # assistant positions counted separately below
        mask_n = int(Wva.sum())
        rec = {"epoch": ep, "params": npar, "train_ce": tot / max(seen, 1),
               "train_acc": correct / max(seen, 1), "val_ce": acc_ce / max(acc_n, 1),
               "val_acc": npred_correct / max(npred, 1),
               "val_asst_acc": (acc_correct / mask_n) if mask_n else None,
               "val_asst_n": mask_n, "lr": lr, "seconds": time.perf_counter() - t0}
        with open(hist_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(" ep %2d/%d  train_ce %.4f  train_acc %.4f  val_ce %.4f  val_acc %.4f  val_asst %.4f (n=%d)  lr %.3f  (%.0fs)"
              % (ep, a.epochs, rec["train_ce"], rec["train_acc"], rec["val_ce"], rec["val_acc"],
                 rec["val_asst_acc"] or 0.0, mask_n, lr, rec["seconds"]))
        lr *= a.lr_decay
        np.savez(os.path.join(outdir, "%s_best.npz" % tag),
                 emb=np.asarray(net.emb.data), h1W=np.asarray(net.h1.W.data), h1b=np.asarray(net.h1.b.data),
                 outW=np.asarray(net.out.W.data), outb=np.asarray(net.out.b.data),
                 __meta__=np.asarray(json.dumps({"kind": "plain_chat", "V": V, "d": a.d, "window": a.window,
                                                 "hidden": a.hidden, "seed": a.seed, "epoch": ep,
                                                 "params": npar, "lr": a.lr, "lr_decay": a.lr_decay,
                                                 "max_windows": cap, "val_windows": a.val_windows})))
    print("wrote %s and %s" % (hist_path, os.path.join(outdir, "%s_best.npz" % tag)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
