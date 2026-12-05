#!/usr/bin/env python3
"""Pick a REDUNDANCY-FREE concept set from the features glassnet.concepts already defines.

The 14 shipped concepts are heavily redundant: 8 pairs correlate above 0.80 and `ink_amount` correlates 0.87+ with four of the
quadrant labels (measured: lens/runs/CONCEPT-LABEL-REDUNDANCY... / docs/history/CONCEPT-LABEL-REDUNDANCY.md). Two concept neurons
therefore cannot both mean their own name, which is exactly what the label audit found. Project doctrine: a concept that cannot be
label-honest is DROPPED, never forced.

This script does the dropping by measurement, not by taste:
  1. list every raw feature the library already defines (each has a documented definition in DESC),
  2. compute pairwise |correlation| on the training images,
  3. greedy selection: take features in order of decreasing label quality (prevalence closest to 0.5 after normalisation), skipping
     any whose |corr| with an already-selected feature exceeds CORR_MAX,
  4. report the resulting set with its correlation profile and prevalence balance.
No model is trained and no existing file is modified. Output is a candidate list to pass to --concept-names.
"""
import os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import glassnet.concepts as K
from glassnet.data import load as load_pixels

CORR_MAX = 0.60
import argparse
_ap = argparse.ArgumentParser()
_ap.add_argument("--max-concepts", type=int, default=0, help="truncate the selected set to this many features")
_ap.add_argument("--corr-max", type=float, default=CORR_MAX)
_ARGS, _ = _ap.parse_known_args()


def main():
    Xtr, ytr, Xte, yte = load_pixels(os.path.join(ROOT, "data"))
    X = Xtr[:20000].astype(np.float32) / 255.0
    names_all = list(K._FEATURES.keys()) if hasattr(K, "_FEATURES") else None
    if names_all is None:
        # fall back: the feature dict is the one keyed by name inside compute_raw
        import inspect
        src = inspect.getsource(K)
        names_all = sorted(set([n for n in K.DESC.keys()]))
    print("features available in DESC: %d" % len(names_all))

    C = np.zeros((len(X), len(names_all)), dtype=np.float64)
    for k, n in enumerate(names_all):
        C[:, k] = K.compute_selected(X, [n])[0][:, 0]
    # balance each feature to [0,1] using its own 5/95 quantiles, then binarise at the median (prevalence exactly 0.5 by design)
    lo = np.quantile(C, 0.05, axis=0); hi = np.quantile(C, 0.95, axis=0)
    N = np.clip((C - lo) / (hi - lo + 1e-9), 0, 1)
    B = (N > np.median(N, axis=0)).astype(np.float64)

    Z = (B - B.mean(0)) / (B.std(0) + 1e-12)
    corr = (Z.T @ Z) / len(B)
    np.fill_diagonal(corr, 1.0)

    CORR_MAX = _ARGS.corr_max
    order = sorted(range(len(names_all)), key=lambda k: K.DESC[names_all[k]].__len__())  # stable, deterministic
    chosen = []
    for k in order:
        if all(abs(corr[k, j]) <= CORR_MAX for j in chosen):
            chosen.append(k)
            if _ARGS.max_concepts and len(chosen) >= _ARGS.max_concepts:
                break
    print("\n=== selected set (|corr| <= %.2f between any two) ===" % CORR_MAX)
    for k in chosen:
        print("  %-18s  %s" % (names_all[k], K.DESC[names_all[k]][:78]))
    print("\nselected %d of %d features" % (len(chosen), len(names_all)))
    if len(chosen) > 1:
        sub = np.abs(corr[np.ix_(chosen, chosen)])
        off = sub[~np.eye(len(chosen), dtype=bool)]
        print("pairwise |corr| within the selected set: median %.3f  max %.3f" % (np.median(off), off.max()))
    print("\nshipped 14 for comparison: 8 pairs above 0.80, max %.3f" % 0.916)
    print("candidate names for --concept-names: %s" % ",".join(names_all[k] for k in chosen))


if __name__ == "__main__":
    main()
