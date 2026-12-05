#!/usr/bin/env python3
"""tools/copy_ablation.py - which weights carry the copying ability?

Why this before any fix: the decay measured from the checkpoints is in **held-out** words (71.0% -> 45.8%) while **taught** words
stay flat at ~83%. Held-out words never appear in training windows, so no memorisation table can help them: the thing that decays
is the copy MECHANISM, not the stored facts. Protecting the wrong half of the model would look like a fix and change nothing.

So this measures, on the best checkpoint, how much held-out copy each parameter tensor is responsible for: each tensor is replaced
by its own mean (a standard mean-ablation: keeps the scale, destroys the variation) and both accuracies are re-measured. The
ranking says which parameters a language-only phase must not be allowed to rewrite.

Usage: copy_ablation.py [--ckpt <path>] [--items 400] [--device gpu]
"""
import argparse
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
    ap.add_argument("--ckpt", default=os.path.join(HERE, "lens/runs/chat/early_s0_ep1000.npz"))
    ap.add_argument("--items", type=int, default=400)
    ap.add_argument("--device", default="gpu")
    ap.add_argument("--out", default="runs/copy_ablation")
    args = ap.parse_args()

    words = json.load(open(os.path.join(CORPUS, "vocab_v12000.json")))
    stoi = {w: i for i, w in enumerate(words)}
    rng = np.random.default_rng(0)
    alpha = [w for w in words if re.fullmatch(r"[a-z]{4,10}", w)]
    rng.shuffle(alpha)
    TAUGHT, HELD = alpha[:len(alpha) // 2], alpha[len(alpha) // 2:]

    m = L.load(args.ckpt, device=args.device)
    V, W = m.V, m.W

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
                prompt = "<|im_start|> user remember this word : %s . %s repeat it . <|im_start|> assistant" % (w, filler)
            else:
                prompt = "<|im_start|> user copy this word : %s <|im_start|> assistant" % w
            ids = encode(prompt)[-W:]
            X[i, W - len(ids):] = ids
            Y[i] = stoi[w]
        return X, Y

    Xta, Yta = make_items(TAUGHT, args.items, seed=2)
    Xhe, Yhe = make_items(HELD, args.items, seed=3)

    def acc(X, Y):
        hits = 0
        for i in range(0, len(X), 200):
            lg = np.asarray(T.backend.to_cpu(m.forward(X[i:i + 200])["logits"].data), dtype=np.float64)[:, :m.V]
            hits += int((lg.argmax(axis=1) == Y[i:i + 200]).sum())
        return 100.0 * hits / len(X)

    base_ta, base_he = acc(Xta, Yta), acc(Xhe, Yhe)
    print("checkpoint %s" % os.path.basename(args.ckpt))
    print("baseline: taught %.1f%%  held-out %.1f%%" % (base_ta, base_he))
    print("\n%-18s %-10s %-14s %-14s %s" % ("tensor", "params", "taught after", "held-out after", "held-out damage"))

    rows = []
    for p in m.parameters():
        original = p.data.copy()
        p.data = np.full_like(p.data, float(np.mean(np.asarray(T.backend.to_cpu(original)))))
        ta, he = acc(Xta, Yta), acc(Xhe, Yhe)
        p.data = original
        rows.append(dict(name=p.name, size=int(original.size), taught=ta, held=he, damage=base_he - he))
        print("%-18s %-10d %-14.1f %-14.1f %+.1f" % (p.name, int(original.size), ta, he, base_he - he), flush=True)

    rows.sort(key=lambda r: -r["damage"])
    os.makedirs(os.path.join(HERE, args.out), exist_ok=True)
    with open(os.path.join(HERE, args.out, "ablation_%s.json" % os.path.basename(args.ckpt).replace(".npz", "")), "w") as f:
        json.dump(dict(ckpt=args.ckpt, baseline_taught=base_ta, baseline_held=base_he, rows=rows), f, indent=1)
    print("\nranked by held-out damage (what a language phase must not rewrite):")
    for r in rows:
        print("  %-18s %+.1f points (taught %+.1f)" % (r["name"], r["damage"], r["taught"] - base_ta))


if __name__ == "__main__":
    main()
