#!/usr/bin/env python3
"""audit_checkpoint.py - re-derive the label-honesty audit AND its confidence intervals, from a checkpoint.

WHY THIS EXISTS. On 2026-12-05 I published "25 of the 26 concepts survive resampling, and the one that does
not is is_a_request at 0.545". Those numbers came from a throwaway script in /tmp, which means the published
claim was not reproducible by anyone including me. This is that script, made permanent, with the instrument
checked before it is trusted.

What it does:
  1. loads a chat checkpoint and held-out windows;
  2. runs `lens.audit` (the project's own instrument) to get each concept's AUROC against its declared target;
  3. RECHECKS a sample of those AUROCs with an independent rank implementation, and prints the difference -
     if the two disagree the tool refuses to bootstrap, because a disagreement means one of them is wrong;
  4. bootstraps every concept (one index draw applied to score AND label) and reports which passes are robust.

Usage:
    python3 lens/scripts/audit_checkpoint.py --ckpt lens/runs/chat/ours30res_s0_best.npz --windows 2000
    python3 lens/scripts/audit_checkpoint.py --ckpt ... --json out.json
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

BAR = 0.55


def auroc(score, tgt):
    """Rank-based AUROC, written here so it can be checked against lens.audit's."""
    score = np.asarray(score, float)
    tgt = np.asarray(tgt, bool)
    n1 = int(tgt.sum())
    n0 = int((~tgt).sum())
    if n1 == 0 or n0 == 0:
        return None
    order = np.argsort(score)
    ranks = np.empty(len(score))
    ranks[order] = np.arange(1, len(score) + 1)
    return float((ranks[tgt].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(PROJ, "lens", "runs", "chat", "ours30res_s0_best.npz"))
    ap.add_argument("--data", default=os.path.join(PROJ, "data", "chat", "prepared_bpe"))
    ap.add_argument("--window", type=int, default=64)
    ap.add_argument("--windows", type=int, default=2000)
    ap.add_argument("--resamples", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()

    ids = np.asarray(np.load(os.path.join(a.data, "ids_v12000.npy"), mmap_mode="r"))
    bounds = np.load(os.path.join(a.data, "bounds_v12000.npy"))
    split = np.load(os.path.join(a.data, "split_v12000.npy"))
    X, y = cd.make_windows(ids, bounds, split, a.window, which=1, max_windows=a.windows)
    net = lens.load(a.ckpt, device="cpu")
    h = net.forward_arrays(X)["concepts"]
    names = [c.name for c in net.concepts]
    targets = {c.name: np.asarray(c.labels(X), bool) for c in net.concepts}

    print("checkpoint : %s" % os.path.basename(a.ckpt))
    print("held-out   : %d windows of %d tokens, %d concepts" % (len(X), a.window, len(names)))

    official = {r["name"]: r["auroc"] for r in lens.audit(net, X)["concepts"]}
    # ---- instrument check first: my rank AUROC against the project's own
    worst = 0.0
    for i, nm in enumerate(names):
        mine = auroc(h[:, i], targets[nm])
        off = official[nm]
        if mine is not None and off is not None:
            worst = max(worst, abs(mine - off))
    print("instrument : my AUROC vs lens.audit max abs difference %.6f" % worst)
    if worst > 1e-9:
        print("REFUSING: the two implementations disagree, so the bootstrap below would be built on a"
              " measurement this tool cannot reproduce.")
        return 4

    rng = np.random.default_rng(a.seed)
    rows = []
    for i, nm in enumerate(names):
        sc, tg = h[:, i], targets[nm]
        point = auroc(sc, tg)
        if point is None:
            rows.append({"name": nm, "auroc": None, "pass_bar": False, "robust": False})
            continue
        vals = []
        for _ in range(a.resamples):
            idx = rng.integers(0, len(sc), len(sc))      # ONE draw for score and label together
            v = auroc(sc[idx], tg[idx])
            if v is not None:
                vals.append(v)
        lo, hi = np.percentile(vals, [2.5, 97.5])
        rows.append({"name": nm, "auroc": point, "lo": float(lo), "hi": float(hi),
                     "pass_bar": bool(point > BAR), "robust": bool(lo > BAR)})

    passes = [r for r in rows if r["pass_bar"]]
    robust = [r for r in rows if r["robust"]]
    print("\nper-concept, weakest first:")
    for r in sorted([r for r in rows if r["auroc"] is not None], key=lambda r: r["auroc"]):
        print("  %-28s AUROC %.3f  CI [%.3f, %.3f]  %s"
              % (r["name"], r["auroc"], r["lo"], r["hi"],
                 "PASS" if r["pass_bar"] else "fail") + ("" if r["robust"] else "   <- pass NOT robust"))
    print("\nSUMMARY: %d concepts, %d pass the %.2f bar, %d of those survive resampling"
          % (len(rows), len(passes), BAR, len(robust)))
    weak = [r["name"] for r in passes if not r["robust"]]
    print("passes that do not survive: %s" % (", ".join(weak) if weak else "none"))

    if a.json:
        json.dump({"checkpoint": os.path.basename(a.ckpt), "windows": len(X), "bar": BAR,
                   "resamples": a.resamples, "instrument_max_abs_diff": worst,
                   "n_concepts": len(rows), "n_pass": len(passes), "n_robust": len(robust),
                   "concepts": rows}, open(a.json, "w"), indent=1)
        print("wrote %s" % a.json)
    return 0


if __name__ == "__main__":
    sys.exit(main())
