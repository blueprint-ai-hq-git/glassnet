#!/usr/bin/env python3
"""Read-only audit of the WIRE STRUCTURE of a trained answer layer: who can vote for what.

WHY: the concept-side sparsity arms (--density-topk-concepts m) keep only m of the V words in each
concept's ROW of answer.W [concepts, vocab]. The published question is about accuracy, but the
mechanism question is coverage: if a word has NO incoming wire from any concept, its logit is 0 for
every input and the model cannot emit it at all. This tool measures that, on the weights themselves.

Reports per checkpoint:
  concepts C, vocab V, nonzeros, density
  words wired per concept  (mean / median / min / max)
  vocab coverage: words with >= 1 incoming nonzero
  word in-degree: how many concepts can vote for a word (mean / median / share with 0)
No verdicts are invented here; every number is computed from the .npz.
"""
import argparse
import sys

import numpy as np


def describe(path, key="answer.W"):
    z = np.load(path)
    if key not in z.files:
        print(f"FAIL: {key} not in {path} (has {list(z.files)[:8]})")
        return None
    W = z[key].astype(np.float64)
    C, V = W.shape
    nz = W != 0.0
    per_concept = nz.sum(axis=1)          # words wired by each concept
    in_deg = nz.sum(axis=0)               # concepts able to vote for each word
    covered = int((in_deg > 0).sum())
    total_wires = int(nz.sum())
    rec = dict(path=path, C=int(C), V=int(V), nnz=total_wires,
               density=total_wires / float(C * V),
               per_concept_mean=float(per_concept.mean()),
               per_concept_median=float(np.median(per_concept)),
               per_concept_min=int(per_concept.min()), per_concept_max=int(per_concept.max()),
               covered=covered, coverage=covered / float(V),
               indeg_mean=float(in_deg.mean()), indeg_median=float(np.median(in_deg)),
               words_zero_indeg=int((in_deg == 0).sum()),
               indeg_p10=float(np.percentile(in_deg, 10)),
               indeg_p90=float(np.percentile(in_deg, 90)))
    print(f"checkpoint {path}  [{key} = {C} concepts x {V} words]")
    print(f"  nonzeros {total_wires:,} of {C * V:,}  density {rec['density']:.4%}")
    print(f"  words wired per concept   mean {rec['per_concept_mean']:.1f}  median {rec['per_concept_median']:.0f}"
          f"  min {rec['per_concept_min']}  max {rec['per_concept_max']}")
    print(f"  vocab coverage            {covered:,}/{V:,} words have >=1 incoming wire  ({rec['coverage']:.2%})")
    print(f"  word in-degree            mean {rec['indeg_mean']:.2f}  median {rec['indeg_median']:.0f}"
          f"  p10 {rec['indeg_p10']:.0f}  p90 {rec['indeg_p90']:.0f}  words with 0 concepts {rec['words_zero_indeg']:,}")
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoints", nargs="+")
    ap.add_argument("--key", default="answer.W")
    args = ap.parse_args()
    for p in args.checkpoints:
        describe(p, args.key)
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
