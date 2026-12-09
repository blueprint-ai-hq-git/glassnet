#!/usr/bin/env python3
"""think70_dump.py - one forward pass over the held-out windows, one npz of concept activations.

WHY THIS EXISTS (G427, PLANS.md round 70 section 421, C1 CALIB70): every naming question this project has
open needs the per-unit scores on held-out windows, and nobody has saved them. This writes that dump so the
calibration sweep is numpy over a file, not a second model load, and so the sweep is reproducible by anyone.

It saves exactly what the sweep needs and nothing else:
  h       float32 [n_windows, n_concepts]   the concept activations
  labels  bool    [n_concepts, n_windows]   each concept's declared target on the same windows
  names   str     [n_concepts]
  fires   float64 [n_concepts]              (h > 0.5).mean(), the project's own fire definition (lens/api.py:215)

Usage:
    python3 lens/scripts/think70_dump.py --ckpt lens/runs/chat/densconmatch_s0_best.npz \
        --windows 4000 --out lens/runs/THINK70-MATCH.npz
"""
import argparse
import json
import os
import sys

import numpy as np

PROJ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJ)
sys.path.insert(0, os.path.join(PROJ, "lens", "scripts"))

import lens                     # noqa: E402
import chat_data as cd          # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", default=os.path.join(PROJ, "data", "chat", "prepared_bpe"))
    ap.add_argument("--window", type=int, default=64)
    ap.add_argument("--windows", type=int, default=4000)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--head", type=int, default=None,
                    help="take the FIRST N windows of the uncapped val set, in order - this is what the "
                         "trainer's own audit does (train_chat_prefix3_density.py:1259 audits Xva[:4000]). "
                         "--windows caps by RANDOM choice, which is a different sample; do not use it to "
                         "reproduce an audit's fires.")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    ids = np.asarray(np.load(os.path.join(a.data, "ids_v12000.npy"), mmap_mode="r"))
    bounds = np.load(os.path.join(a.data, "bounds_v12000.npy"))
    split = np.load(os.path.join(a.data, "split_v12000.npy"))
    if a.head is not None:
        X, y = cd.make_windows(ids, bounds, split, a.window, which=1)
        X, y = X[:a.head], y[:a.head]
    else:
        X, y = cd.make_windows(ids, bounds, split, a.window, which=1, max_windows=a.windows)

    net = lens.load(a.ckpt, device=a.device)
    h = np.asarray(net.forward_arrays(X)["concepts"], dtype=np.float32)
    names = [c.name for c in net.concepts]
    labels = np.stack([np.asarray(c.labels(X), bool) for c in net.concepts], axis=0)
    fires = (h > 0.5).mean(axis=0)

    np.savez_compressed(a.out, h=h, labels=labels, names=np.array(names),
                        fires=fires.astype(np.float64))

    summary = {
        "ckpt": os.path.basename(a.ckpt),
        "n_windows": int(h.shape[0]),
        "n_tokens": int(h.shape[0]) * int(a.window),
        "n_concepts": int(h.shape[1]),
        "out": a.out,
        "out_bytes": os.path.getsize(a.out),
        "labels_with_no_positive": [names[i] for i in range(len(names)) if labels[i].sum() == 0],
        "labels_with_no_negative": [names[i] for i in range(len(names)) if (~labels[i]).sum() == 0],
    }
    print(json.dumps(summary, indent=1))
    with open(a.out + ".summary.json", "w") as fh:
        json.dump(summary, fh, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
