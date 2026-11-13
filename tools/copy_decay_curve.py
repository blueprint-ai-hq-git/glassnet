#!/usr/bin/env python3
"""tools/copy_decay_curve.py - read the copy decay off the SAVED checkpoints, not off a log.

The project's record says copy peaked at 70.2% held-out at step 1000 and fell to 46.5% by step 4000 as language improved, and
that no checkpoint had both. Those numbers were reported from training logs; this measures the same thing from the checkpoints
themselves, which is what a later fix has to be compared against.

It reuses the copy task's own definitions exactly (same vocabulary file, same taught/held-out split from the same rng seed, same
three prompt forms, same item seeds 2+100*seed and 3+100*seed, same 600 eval items), so the numbers are directly comparable to
the trainer's own printed accuracy. If this tool disagrees with the recorded figures, the recorded figures were not reproducible
and that is the finding.

Usage: copy_decay_curve.py [--ckpt-glob lens/runs/chat/early_s0_ep*.npz] [--items 600] [--device gpu]
"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CORPUS = os.path.join(HERE, "data", "chat", "prepared_mix_ctrl_honest")
os.environ["CHAT_DATA_DIR"] = CORPUS
sys.path.insert(0, HERE)
from lens import api as L          # noqa: E402
from lens import tensor as T       # noqa: E402

TOKEN_RE = re.compile(r"[A-Za-z']+|[0-9]+|[^\sA-Za-z0-9]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="*", default=None)
    ap.add_argument("--items", type=int, default=600)
    ap.add_argument("--device", default="gpu")
    ap.add_argument("--out", default="runs/copy_decay")
    args = ap.parse_args()

    words = json.load(open(os.path.join(CORPUS, "vocab_v12000.json")))
    stoi = {w: i for i, w in enumerate(words)}
    # identical to the trainer: candidates are lowercase 4-10 letter words, shuffled with rng(0), half never trained on
    rng = np.random.default_rng(0)
    alpha = [w for w in words if re.fullmatch(r"[a-z]{4,10}", w)]
    rng.shuffle(alpha)
    n_half = len(alpha) // 2
    TAUGHT, HELD = alpha[:n_half], alpha[n_half:]
    print("taught words %d | held-out words %d" % (len(TAUGHT), len(HELD)))

    ckpts = args.ckpts or sorted(glob.glob(os.path.join(HERE, "lens/runs/chat/early_s0_ep*.npz")),
                                 key=lambda p: int(re.search(r"ep(\d+)", p).group(1)))
    ckpts += [p for p in (os.path.join(HERE, "lens/runs/chat/early_s0_best.npz"),
                          os.path.join(HERE, "lens/runs/chat/early_s0_final.npz")) if os.path.exists(p)]
    if not ckpts:
        raise SystemExit("no checkpoints found")

    model = L.load(ckpts[0], device=args.device)
    V, W = model.V, model.W

    def encode(text):
        return [stoi.get(t.lower(), stoi["<unk>"]) for t in TOKEN_RE.findall(text)]

    def make_items(ws, n, seed):
        r = np.random.default_rng(seed)
        X = np.zeros((n, W), dtype=np.int64)
        Y = np.zeros(n, dtype=np.int64)
        for i in range(n):
            w = ws[int(r.integers(0, len(ws)))]
            form = int(r.integers(0, 3))
            if form == 0:
                prompt = "<|im_start|> user the secret word is %s . what is the secret word ? <|im_start|> assistant" % w
            elif form == 1:
                filler = " ".join(ws[int(r.integers(0, len(ws)))] for _ in range(int(r.integers(0, 4))))
                prompt = ("<|im_start|> user remember this word : %s . %s repeat it . <|im_start|> assistant" % (w, filler))
            else:
                prompt = "<|im_start|> user copy this word : %s <|im_start|> assistant" % w
            ids = encode(prompt)[-W:]
            X[i, W - len(ids):] = ids
            Y[i] = stoi[w]
        return X, Y

    Xta, Yta = make_items(TAUGHT, args.items, seed=2)
    Xhe, Yhe = make_items(HELD, args.items, seed=3)

    def accuracy(m, X, Y):
        hits = 0
        for i in range(0, len(X), 200):
            lg = np.asarray(T.backend.to_cpu(m.forward(X[i:i + 200])["logits"].data), dtype=np.float64)[:, :m.V]
            hits += int((lg.argmax(axis=1) == Y[i:i + 200]).sum())
        return 100.0 * hits / len(X)

    rows = []
    for path in ckpts:
        m = L.load(path, device=args.device)
        ta, he = accuracy(m, Xta, Yta), accuracy(m, Xhe, Yhe)
        name = os.path.basename(path)
        rows.append(dict(ckpt=name, taught=ta, held=he))
        print("%-24s taught %5.1f%%   held-out %5.1f%%" % (name, ta, he), flush=True)

    os.makedirs(os.path.join(HERE, args.out), exist_ok=True)
    with open(os.path.join(HERE, args.out, "curve.json"), "w") as f:
        json.dump(dict(items=args.items, rows=rows), f, indent=1)
    print("[wrote] %s/curve.json" % args.out)
    recorded = "recorded in the project log: held-out 70.2%% at step 1000, 46.5%% at step 4000"
    print(recorded)


if __name__ == "__main__":
    main()
