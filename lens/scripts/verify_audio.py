#!/usr/bin/env python3
"""verify_audio.py - recompute an audio checkpoint's validation accuracy from the file alone.

WHY (2026-12-05). The audio line was published as "provisional" for two reasons: it is one seed, and the
accuracy figure came from the trainer's own log rather than from a checkpoint. This closes the second one.
It loads a saved checkpoint, rebuilds nothing from memory, and recomputes validation accuracy and per-concept
AUROC over the same holdout windows the trainer used (split == 1), so the number either reproduces or it does not.

It also prints what it cannot verify: the checkpoint holds trained weights only, so anything that depended on the
training run's random state (the order of windows inside an epoch) is not re-derived here.

Usage: python3 lens/scripts/verify_audio.py [--ckpt path.npz]
"""
import argparse
import json
import os
import sys

import numpy as np

PROJ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJ)
sys.path.insert(0, os.path.join(PROJ, "lens", "scripts"))

import lens.audio as A            # noqa: E402
from lens import tensor as T      # noqa: E402
from lens import backend as B     # noqa: E402
import train_audio as TA          # noqa: E402  (reuse its auroc / first_true_class, do not re-implement)

CACHE = os.path.join(PROJ, "data", "audio", "audio_v1.npz")
META = os.path.join(PROJ, "data", "audio", "audio_v1_meta.json")
BATCH = 128


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(PROJ, "lens", "runs", "audio", "audio_v1_ep31.npz"))
    a = ap.parse_args()

    z = np.load(CACHE)
    X, Y, split = z["X"], z["Y"], z["split"]
    concepts = json.load(open(META))["concepts"]
    va = np.where(split == 1)[0]
    C_order = [1, 0]                       # has_voiced beats is_silence, as in the trainer
    K = Y.shape[1]

    print("recomputing from the checkpoint alone")
    print("  checkpoint : %s (%.0f KB)" % (os.path.basename(a.ckpt), os.path.getsize(a.ckpt) / 1024))
    print("  holdout    : %d of %d windows (split == 1)" % (len(va), len(X)))
    print("  concepts   : %s" % ", ".join(concepts))

    # REFUSE ON MISMATCH. The saved audio checkpoints declare K=5 concepts and C=5 classes; the data on
    # disk now holds 2 concepts (the other four were dropped by the label-honesty audit AFTER these
    # checkpoints were written). Evaluating them against the 2-concept targets produced a meaningless
    # 3.38% instead of an error, which is the silent-mismatch failure this project bans. Check first.
    with np.load(a.ckpt, allow_pickle=False) as cz:
        cmeta = json.loads(str(cz["__meta__"])) if "__meta__" in cz.files else {}
    ck_k = int(cmeta.get("K", 0)) or (cz["concept.W"].shape[1] if "concept.W" in cz.files else 0)
    ck_c = int(cmeta.get("C", 0)) or (cz["answer.W"].shape[1] if "answer.W" in cz.files else 0)
    data_k = int(Y.shape[1])
    data_c = len(set(map(tuple, np.unique(Y, axis=0))))
    if ck_k != data_k:
        print("REFUSING: the checkpoint was trained with %d concepts but %s now holds %d."
              % (ck_k, os.path.basename(CACHE), data_k))
        print("  checkpoint concepts: %s" % [c.get("name") for c in cmeta.get("concepts", [])])
        print("  data concepts      : %s" % concepts)
        print("  So this checkpoint and this data are different configurations. Its accuracy cannot be")
        print("  recomputed from the file on disk, and a number produced by forcing them together would be")
        print("  meaningless. Re-run the audio line under the current concept set, or regenerate the data")
        print("  for the checkpoint's concept set. NOT REPRODUCED.")
        return 1

    net = A.load(a.ckpt, device="cpu")
    nv = len(va)
    # the class count is read from the network's own output, not assumed: my first version hardcoded 10
    # and crashed with "could not broadcast (128,5) into (128,10)" - the audio head has 5 classes.
    parts_lo, parts_h = [], []
    for b in range(int(np.ceil(nv / BATCH))):
        i0, i1 = b * BATCH, min((b + 1) * BATCH, nv)
        ids = va[i0:i1]
        lo, h = net.forward(T.Tensor(B.to_dev(X[ids])))
        parts_lo.append(B.to_cpu(lo.data))
        parts_h.append(B.to_cpu(h.data))
    vlogits = np.concatenate(parts_lo, axis=0)
    vh = np.concatenate(parts_h, axis=0)
    print("  head       : %d classes, %d concepts (read from the checkpoint)" % (vlogits.shape[1], vh.shape[1]))
    yva, _ = TA.first_true_class(np.ascontiguousarray(Y[va].astype(np.float32)), C_order)
    acc = float(np.mean(np.argmax(vlogits, axis=1) == yva))
    aucs = {concepts[c]: round(TA.auroc(Y[va, c].astype(np.float32), vh[:, c]), 4) for c in range(K)}

    log = json.load(open(os.path.join(PROJ, "lens", "runs", "audio", "audio_v1_log.json")))
    # the file may be audio_v1_ep{N}.npz (best) or audio_v1_full_ep{N}.npz (every epoch); strip both,
    # otherwise the lookup found no row and reported NO COMPARISON while the measurement itself was fine
    ep = os.path.basename(a.ckpt).replace(".npz", "").split("_ep")[-1]
    rec = next((r for r in log["history"] if str(r["epoch"]) == ep), None)

    print("\n  recomputed val accuracy : %.6f" % acc)
    if rec:
        print("  trainer recorded for it : %.6f (epoch %s)" % (rec["val_acc"], ep))
        print("  difference              : %.6f" % abs(acc - rec["val_acc"]))
        same = abs(acc - rec["val_acc"]) < 5e-4
    else:
        print("  the log has no record for epoch %s, so nothing to compare against" % ep)
        same = None
    print("  recomputed AUROC        : %s" % aucs)

    print("\nWHAT THIS DOES AND DOES NOT VERIFY")
    print("  does   : the weights reproduce this accuracy on the same holdout, independently of the log")
    print("  does not: any run-to-run randomness inside training (window order), and it is still ONE seed")
    print("  verdict: %s" % ("REPRODUCED" if same else ("NOT REPRODUCED" if same is False else "NO COMPARISON")))
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main())
