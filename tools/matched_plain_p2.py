#!/usr/bin/env python3
"""MATCHED PLAIN CONTROL for the Phase-2 readable model (10,173 params) - the missing half of the 4.96-point headline.

WHY. `gates/phase2_train.py` compares its readable model against a JSON file, `runs/phase1/baseline_summary.json`, which holds
86.69% +/- 0.59 from a **784 -> 128 -> 10** net: **101,770 parameters**, vs the readable model's **10,173**. That is 10x the
capacity on the other side of the comparison, so the published "readable is 4.96 points worse" cannot be read as the cost of
readability. The rule-less readable model in lens/scripts/train_image.py was already measured at -1.53 +/- 0.44 against a
MATCHED plain control; this tool does the same favour for the real Phase-2 architecture, which has the 32-rule layer.

WHAT IT DOES. Reuses `gates/phase1_fmnist.py` **itself** - its `load_fmnist` and its `run_seed` - so the training loop, data
normalisation, shuffle stream, init stream and evaluation are byte-identical to the Phase-1 baseline. The ONLY change is
`--hidden`, set so the plain net has as close as possible to the readable model's 10,173 parameters:
    784 -> 13 -> 10 = 784*13 + 13 + 13*10 + 10 = 10,345 params   (+1.7% vs 10,173)
Schedule held at the reference: 10 epochs, batch 128, lr 0.1 (the same schedule phase2_train.py says it uses).
`run_seed` writes checkpoints and curves into a module-level RUNS directory, so RUNS is redirected to runs/matched_plain_p2/
BEFORE any call - the Phase-1 baseline records in gates/runs/phase1/ are never touched.

PREDICTIONS, WRITTEN BEFORE THE RUN:
  P1  the matched plain net scores materially BELOW 86.69% - specifically at most 85.5% - because 10x less capacity is 10x less
      capacity on Fashion-MNIST. If it scores about the same as the 101,770-param net, capacity is not the explanation for the
      published gap and my correction is wrong.
  P2  the Phase-2 readable model (81.73% post-prune, 81.09% pre-prune) is within about 2 points of this matched control, i.e.
      most of the 4.96 points is capacity, not readability.
  P3  the matched gap stays negative: the readable model does not beat a same-size plain net either. Readability costs
      something; the question is only how much.
FALSIFIER: if the matched plain control scores >= 85.5%, then a 10x-smaller plain net still nearly matches the 101k net, the
capacity story collapses, and the published 4.96 must stand as the cost of readability. In that case
docs/history/READABILITY-GAP-CORRECTION.md gets retracted where it was published.
Run: python3 tools/matched_plain_p2.py
"""
import argparse, json, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "gates"))
os.chdir(ROOT)

import numpy as np
import phase1_fmnist as P1

OUT = os.path.join(ROOT, "runs", "matched_plain_p2")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hidden", type=int, default=13, help="10,345 params vs the readable model's 10,173")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    a = ap.parse_args()

    os.makedirs(OUT, exist_ok=True)
    P1.RUNS = OUT          # redirect BEFORE any write, so gates/runs/phase1 is untouched
    print("writing to %s (Phase-1 records in gates/runs/phase1 are NOT touched)" % OUT)
    print("plain 784 -> %d -> 10 = %d params, vs readable 10,173 params" % (a.hidden, 795 * a.hidden + 10))

    Xtr, ytr, Xte, yte = P1.load_fmnist(P1.DATA_DIR)
    finals, bests = {}, {}
    for s in a.seeds:
        info = P1.run_seed(s, Xtr, ytr, Xte, yte, a)
        finals[s] = 100.0 * info["final_test"]
        bests[s] = 100.0 * info["best_test"]
        print("seed %d: final %.2f%%  best %.2f%%" % (s, finals[s], bests[s]))
    m = float(np.mean(list(finals.values())))
    sd = float(np.std(list(finals.values())))
    print("\nMATCHED PLAIN CONTROL: %.2f%% +/- %.2f  (seeds %s)" % (m, sd, ", ".join("%.2f" % v for v in finals.values())))
    print("Phase-1 baseline (101,770 params): 86.69% +/- 0.59")
    print("Phase-2 readable, post-prune      : 81.73% (82.35 / 81.33 / 81.51)")
    print("Phase-2 readable, pre-prune       : 81.09%")
    print("")
    print("readable vs matched plain (post-prune): %+.2f points" % (81.73 - m))
    print("readable vs matched plain (pre-prune) : %+.2f points" % (81.09 - m))
    print("readable vs the 101,770-param net     : %+.2f points (the published 4.96)" % (81.73 - 86.69))
    print("P1 matched plain <= 85.5%%            -> %s" % ("HOLDS" if m <= 85.5 else "FAILED"))
    gap = 81.73 - m
    print("P2 |readable - matched plain| <= 2.0  -> %s (%.2f)" % ("HOLDS" if abs(gap) <= 2.0 else "FAILED", gap))
    print("P3 gap stays negative                  -> %s" % ("HOLDS" if gap < 0 else "FAILED"))
    if m >= 85.5:
        print("FALSIFIER TRIGGERED: a 10x smaller plain net still scores %.2f%%, so capacity does NOT explain the gap." % m)
    json.dump({"hidden": a.hidden, "params": 795 * a.hidden + 10, "epochs": a.epochs, "lr": a.lr, "batch": a.batch,
               "finals": finals, "bests": bests, "mean": m, "std": sd},
              open(os.path.join(OUT, "matched_plain_summary.json"), "w"), indent=1)
    print("\nsaved: runs/matched_plain_p2/matched_plain_summary.json")
    print("MATCHED-PLAIN-P2 COMPLETE")


if __name__ == "__main__":
    main()
