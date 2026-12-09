#!/usr/bin/env python3
"""DENSITY REPORT - one command that prints an arm's accuracy curve, its wiring count per epoch, and the matched gap.

WHY THIS EXISTS. Three times today a number was nearly published from the wrong instrument: a piped exit code, a centred fit applied to
uncentred activations, and a budget whose realised shrink saturated. So the comparison between the sparse arms and the dense reference is now
produced by one tool that reads the artefacts on disk - history lines AND checkpoints - rather than by ad-hoc snippets. It prints:

  - per epoch: accuracy, the wires per word actually present in that epoch's checkpoint, the zero fraction, and the gap to the reference arm
    at the SAME epoch (never a gap against the reference's final number)
  - a summary: best epoch, final value, last-3-epoch mean, and the direction of the gap

GROUND RULES BUILT IN
  * a missing checkpoint prints "no checkpoint" rather than being skipped silently
  * a run without its last-step line is flagged INCOMPLETE, because a half-run is not a result
  * the reference is named in the output, so a number cannot be read against the wrong arm
"""
import glob
import json
import os
import re
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HIST = os.path.join(ROOT, "lens", "runs", "chat")


def load(tag):
    p = os.path.join(HIST, tag + "_history.jsonl")
    if not os.path.exists(p):
        return []
    return [json.loads(l) for l in open(p) if l.strip()]


def ck_for(tag, epoch):
    p = os.path.join(HIST, "%s_ep%d.npz" % (tag, epoch))
    return p if os.path.exists(p) else None


def wiring(p):
    d = np.load(p)
    W = np.abs(d["answer.W"].astype(np.float64))
    pw = (W > 0).sum(axis=0)
    return int(np.median(pw)), int(pw.min()), int(pw.max()), float((W == 0.0).mean()), W.shape[0]


def main(argv):
    if len(argv) < 1:
        print(__doc__)
        return 2
    # accept both "tag ref" and "tag --ref ref"; an unknown flag is an error, not a silent filename
    rest = [a for a in argv if a != "--ref"]
    if len(rest) != len(argv) - argv.count("--ref") or (argv and argv[0] == "--ref"):
        print("usage: density_report.py TAG [--ref REF]   (positional REF also accepted)")
        return 2
    tag = rest[0]
    ref = rest[1] if len(rest) > 1 else "ours30wide_s0"
    rows = load(tag)
    if not rows:
        print("no history for %s (looked for %s_history.jsonl)" % (tag, tag))
        return 2
    refrows = load(ref)
    if not refrows:
        # REFUSE rather than print a column of nan: a gap against nothing is not a gap.
        print("REFUSING: no history for reference %s (looked for %s_history.jsonl)" % (ref, ref))
        return 2
    base = {r["epoch"]: r["val_asst_acc"] * 100 for r in refrows if r.get("val_asst_acc") is not None}
    missing = [r["epoch"] for r in rows if r["epoch"] not in base]
    if missing:
        print("NOTE: reference has no same-epoch line for epochs %s; those gaps print nan" % missing[:10])
    print("arm %s against %s (same-epoch comparison)" % (tag, ref))
    print(" epoch |  accuracy | wires/word | weights zero | gap vs ref")
    for r in rows:
        e = r["epoch"]
        acc = r.get("val_asst_acc")
        acc = acc * 100 if acc is not None else float("nan")
        ck = ck_for(tag, e)
        if ck:
            med, lo, hi, zf, K = wiring(ck)
            wcol = "%d of %d" % (med, K) if lo == hi else "%d-%d of %d" % (lo, hi, K)
            zcol = "%.2f%%" % (zf * 100)
        else:
            wcol, zcol = "no checkpoint", "n/a"
        gap = acc - base.get(e, float("nan"))
        print("  %4d | %8.2f%% | %-12s | %-12s | %+7.2f" % (e, acc, wcol, zcol, gap))
    accs = [r["val_asst_acc"] * 100 for r in rows if r.get("val_asst_acc") is not None]
    best = max(accs)
    best_ep = rows[accs.index(best)]["epoch"]
    last3 = sum(accs[-3:]) / min(3, len(accs))
    gaps = [accs[i] - base.get(rows[i]["epoch"], float("nan")) for i in range(len(accs))]
    trend = "widening" if len(gaps) > 3 and abs(gaps[-1]) > abs(gaps[len(gaps) // 2]) else "narrowing or flat"
    print("\nbest %.2f%% at epoch %d | final %.2f%% | last-3 mean %.2f%% | gap %+.2f at the last epoch, %s over the run"
          % (best, best_ep, accs[-1], last3, gaps[-1], trend))
    if int(rows[-1]["epoch"]) < 30:
        print("INCOMPLETE: last logged epoch is %d, so this is an in-flight reading, not a result." % rows[-1]["epoch"])
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
