#!/usr/bin/env python3
"""Check the concept-side sparsity constraint (--density-topk-concepts m) on a TRAINED
answer layer, not on a synthetic matrix.

Measures, per concept row of answer.W [concepts, vocab]:
  nnz          number of exact nonzeros
  top20_share  share of the row's total |weight| held by its 20 largest entries
Verdict B1 passes when every row has exactly m nonzeros and top20_share == 1.000.

Usage: python3 tools/check_concept_sparsity.py lens/runs/chat/denscon20_s0_best.npz --m 20
"""
import argparse
import sys

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--m", type=int, default=20, help="expected nonzeros per concept row")
    ap.add_argument("--key", default="answer.W")
    args = ap.parse_args()

    z = np.load(args.checkpoint)
    if args.key not in z.files:
        print(f"FAIL: {args.key} not in {args.checkpoint} (has {z.files})")
        return 1
    W = z[args.key].astype(np.float64)
    C, V = W.shape

    nnz = (W != 0.0).sum(axis=1)
    total = np.abs(W).sum(axis=1)
    order = np.argsort(-np.abs(W), axis=1)
    top = np.take_along_axis(np.abs(W), order[:, : args.m], axis=1).sum(axis=1)
    share = np.where(total > 0, top / np.maximum(total, 1e-30), 0.0)

    print(f"checkpoint   {args.checkpoint}  ({args.key} = {C} concepts x {V} words)")
    print(f"expected nnz per concept {args.m}")
    print(f"nnz          min {nnz.min()}  median {int(np.median(nnz))}  max {nnz.max()}  "
          f"rows exactly {args.m}: {int((nnz == args.m).sum())}/{C}")
    print(f"top{args.m}_share  min {share.min():.6f}  median {np.median(share):.6f}  "
          f"max {share.max():.6f}  rows == 1.0: {int((share > 1.0 - 1e-9).sum())}/{C}")
    dense_words = (W != 0.0).sum(axis=0)
    print(f"words wired per concept  mean {nnz.mean():.1f}  (dense layer would be {V})")
    print(f"mean |w| over all nonzeros {np.abs(W[W != 0]).mean():.6f}  "
          f"largest single |w| {np.abs(W).max():.4f}")

    ok = bool((nnz == args.m).all() and (share > 1.0 - 1e-9).all())
    print("B1 " + ("PASS" if ok else "FAIL") +
          f": every concept holds exactly {args.m} nonzeros and their top-{args.m} share is 1.000")
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
