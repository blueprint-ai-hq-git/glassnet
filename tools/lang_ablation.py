#!/usr/bin/env python3
"""tools/lang_ablation.py - which parameters actually carry LANGUAGE accuracy?

Why: the 50M-parameter target is a budget question, and this project has already measured that some of the budget is dead weight on
the COPY task - `dmix` is 8,388,608 parameters (51% of the loaded model) with 0.0 points of copy damage when ablated and 0.0000
relative drift between checkpoints (docs/history/COPY-WEIGHTS.md). What was never measured is whether `dmix` earns its half of the
model on the LANGUAGE objective, which is the objective a 50M model is actually for.

Same method as the copy ablation, so the two tables are comparable: each parameter tensor is replaced by its own mean (scale kept,
variation destroyed) and language accuracy on the held-out matched split is re-measured.

Usage: lang_ablation.py [--ckpt <path>] [--windows 2000] [--device gpu]
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CORPUS = os.path.join(HERE, "data", "chat", "prepared_mix_ctrl_honest")
os.environ["CHAT_DATA_DIR"] = CORPUS
sys.path.insert(0, HERE)
from glassnet import facade          # noqa: E402
from lens import api as L            # noqa: E402
from lens import tensor as T         # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(HERE, "lens/runs/chat/early_s0_ep1000.npz"))
    ap.add_argument("--mode", choices=["mean", "zero"], default="zero",
                help="what to replace a tensor with. ZERO is the default because MEAN-ABLATION IS INVALID for these weight matrices: replacing a matrix with its mean keeps its rank-1 direction and most of its output, which is how dmix measured 0.00 damage while its term is 2828%% of the main logits and flips the argmax on 98.8%% of windows")
    ap.add_argument("--windows", type=int, default=2000)
    ap.add_argument("--device", default="gpu")
    ap.add_argument("--out", default="runs/lang_ablation")
    args = ap.parse_args()

    d = facade.load_chat(window=32, max_windows=args.windows, corpus_dir=CORPUS)
    Xva, Yva = np.asarray(d.Xva), np.asarray(d.yva)
    print("held-out language windows: %d" % len(Xva))

    m = L.load(args.ckpt, device=args.device)

    def acc():
        h = 0
        for i in range(0, len(Xva), 150):
            lg = np.asarray(T.backend.to_cpu(m.forward(Xva[i:i + 150])["logits"].data),
                            dtype=np.float64)[:, :m.V]
            h += int((lg.argmax(axis=1) == Yva[i:i + 150]).sum())
        return 100.0 * h / len(Xva)

    base = acc()
    print("checkpoint %s" % os.path.basename(args.ckpt))
    print("baseline language accuracy %.2f%% (params %d)" % (base, sum(int(p.data.size) for p in m.parameters())))
    print("\n%-14s %-11s %-14s %s" % ("tensor", "params", "language after", "damage"))

    rows = []
    for p in m.parameters():
        original = p.data.copy()
        cpu = np.asarray(T.backend.to_cpu(original))
        fill = float(np.mean(cpu)) if args.mode == "mean" else 0.0
        p.data = T.backend.to_dev(np.full_like(cpu, fill))
        a = acc()
        p.data = original
        rows.append(dict(name=p.name, size=int(cpu.size), language=a, damage=base - a))
        print("%-14s %-11d %-14.2f %+.2f" % (p.name, int(cpu.size), a, base - a), flush=True)

    os.makedirs(os.path.join(HERE, args.out), exist_ok=True)
    with open(os.path.join(HERE, args.out, "lang_%s.json" % os.path.basename(args.ckpt).replace(".npz", "")), "w") as f:
        json.dump(dict(ckpt=args.ckpt, baseline=base, rows=rows), f, indent=1)
    rows.sort(key=lambda r: -r["damage"])
    print("\nranked by language damage (what a parameter budget must buy):")
    for r in rows:
        share = 100.0 * r["size"] / sum(x["size"] for x in rows)
        print("  %-14s %+6.2f points   (%.1f%% of the parameters)" % (r["name"], r["damage"], share))


if __name__ == "__main__":
    main()
