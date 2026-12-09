#!/usr/bin/env python3
"""Concept-density audit for a chat checkpoint.

WHY: the concept-side sparsity arm (densconmatch_s0) was launched because the
word-axis arm denscon20_s0 kept 20 of 6,256 words per concept row - 840 live
wires of 262,752 (0.32%) - and the MEDIAN WORD received zero concepts. This
script measures, from the checkpoint itself, the numbers that defect is about:
how many W entries are nonzero, how many words are covered at all, and the
median number of concepts per word.

Usage:
  python3 lens/scripts/audit_concept_density.py OUT.json CKPT.npz [CKPT.npz ...]

The mask is flat_k, so a wired entry is one whose value is not exactly 0.0.
It prints and stores only numbers read from the file; it never infers.
"""
import json
import sys

import numpy as np


def audit(path: str) -> dict:
    with np.load(path, allow_pickle=False) as z:
        keys = list(z.keys())
        wkey = None
        # answer.W is (concepts, vocab): the concept->word wiring this audit is about.
        for cand in ("answer.W", "W", "concept_W", "Wc"):
            if cand in z:
                wkey = cand
                break
        if wkey is None:
            raise SystemExit(f"{path}: no W-like array among {keys}")
        W = np.asarray(z[wkey])
    if W.ndim != 2:
        raise SystemExit(f"{path}: {wkey} is {W.shape}, expected 2-D")
    nz = (W != 0.0)
    row_nz = nz.sum(axis=1)
    col_nz = nz.sum(axis=0)
    vocab = int(W.shape[1])
    covered = int((col_nz > 0).sum())
    return {
        "file": path,
        "array": wkey,
        "W_shape": [int(W.shape[0]), int(W.shape[1])],
        "nonzero": int(nz.sum()),
        "total": int(W.size),
        "density_pct": round(100.0 * float(nz.sum()) / float(W.size), 3),
        "row_nonzero_min": int(row_nz.min()),
        "row_nonzero_median": float(np.median(row_nz)),
        "row_nonzero_max": int(row_nz.max()),
        "words_covered": covered,
        "vocab": vocab,
        "words_pct": round(100.0 * covered / vocab, 3),
        "median_concepts_per_word": float(np.median(col_nz)),
        "max_concepts_per_word": int(col_nz.max()),
    }


def main(argv):
    if len(argv) < 3:
        raise SystemExit(__doc__)
    out_path = argv[1]
    rows = [audit(p) for p in argv[2:]]
    with open(out_path, "w") as f:
        json.dump(rows, f, indent=1)
    print(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main(sys.argv)
