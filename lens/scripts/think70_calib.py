#!/usr/bin/env python3
"""think70_calib.py - the calibrated operating point, from a concept-activation dump. Numpy only.

WHY THIS EXISTS (PLANS.md round 70, G421/G422, pre-registered 2026-12-09 13:48 before any number existed):
the naming counts this project quotes are taken at one fixed cut (h > 0.5) for every unit. The open question is
whether the dense arm's missing names are a property of the representation or of that cut.

Definitions used here are copied from the project's own instrument, so the numbers are comparable:
  fire at threshold T  := h[:, i] > T                    (lens/api.py:215 uses 0.5)
  precision            := P(label | fire)
  recall               := P(fire | label)
  a "name"             := precision >= 0.5 AND recall >= 0.5

Reported per unit and summarised:
  n_cal      units that reach p>=0.5 AND r>=0.5 at SOME threshold of their own (the G421 metric)
  n_cal_half the same, but the threshold is chosen on half A and scored on half B - an out-of-sample guard
             against the in-sample optimism n_cal carries by construction. NOT the bar; printed beside it.
  n_names    units reaching p>=0.5 AND r>=0.5 at each fixed cut in {0.30, 0.50, 0.70, 0.90}  (G422)
  best_f1    each unit's best F1 threshold with its p, r, fires/support

Usage:
    python3 lens/scripts/think70_calib.py --dump lens/runs/THINK70-MATCH.npz \
        --replies lens/runs/chat/densconmatch_s0_replies.json --out lens/runs/THINK70-MATCH.json
"""
import argparse
import json
import os
import sys

import numpy as np

CUTS = (0.30, 0.50, 0.70, 0.90)


def auroc(score, tgt):
    score = np.asarray(score, float)
    tgt = np.asarray(tgt, bool)
    n1 = int(tgt.sum())
    n0 = int((~tgt).sum())
    if n1 == 0 or n0 == 0:
        return None
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(score))
    ranks[order] = np.arange(1, len(score) + 1)
    # average ties so the value matches a standard rank AUROC
    _, inv, cnt = np.unique(score, return_inverse=True, return_counts=True)
    if (cnt > 1).any():
        sums = np.zeros(len(cnt))
        np.add.at(sums, inv, ranks)
        ranks = (sums / cnt)[inv]
    return float((ranks[tgt].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def pr_at(score, tgt, thr):
    fire = score > thr
    n_fire = int(fire.sum())
    n_pos = int(tgt.sum())
    if n_fire == 0 or n_pos == 0:
        return None
    tp = int((fire & tgt).sum())
    return tp / n_fire, tp / n_pos, n_fire / len(score)


def sweep(score, tgt, lo=None, hi=None):
    """Return (feasible, best_thr, best_f1, best_pr, n_scanned)."""
    s = score if (lo is None and hi is None) else score[lo:hi]
    t = tgt if (lo is None and hi is None) else tgt[lo:hi]
    if int(t.sum()) == 0 or int((~t).sum()) == 0:
        return False, None, None, None, 0
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    t_sorted = t[order].astype(np.int64)
    cum_pos = np.cumsum(t_sorted)
    n = len(s)
    pos = int(cum_pos[-1])
    # fire = everything ranked at or above index k (k = 0 .. n-1); threshold between s[k-1] and s[k]
    idx = np.arange(n)
    fire_count = n - idx
    tp = pos - np.concatenate(([0], cum_pos[:-1]))
    # drop k where s_sorted[k] == s_sorted[k-1] (mid-tie boundaries are not real thresholds)
    keep = np.ones(n, bool)
    keep[1:] = s_sorted[1:] != s_sorted[:-1]
    idx, fire_count, tp = idx[keep], fire_count[keep], tp[keep]
    prec = tp / np.maximum(fire_count, 1)
    rec = tp / pos
    feas = (prec >= 0.5) & (rec >= 0.5)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    j = int(np.argmax(np.where(feas, f1, -1.0))) if feas.any() else int(np.argmax(f1))
    k = int(idx[j])
    thr = float(s_sorted[k])
    best = (float(prec[j]), float(rec[j]), float(fire_count[j] / n))
    return bool(feas.any()), thr, float(f1[j]), best, int(len(idx))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True)
    ap.add_argument("--replies", default=None, help="arm's *_replies.json, for the G421 void check")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tolerance", type=float, default=0.01)
    a = ap.parse_args()

    z = np.load(a.dump, allow_pickle=False)
    h = np.asarray(z["h"], np.float64)
    labels = np.asarray(z["labels"], bool)
    names = [str(x) for x in z["names"]]
    n_win, n_c = h.shape

    official_fires = {}
    if a.replies:
        rep = json.load(open(a.replies))
        rows = rep["audit"]["concepts"] if isinstance(rep.get("audit"), dict) else rep["audit"]
        official_fires = {r["name"]: r.get("fires") for r in rows}

    out_rows = []
    for i, nm in enumerate(names):
        sc, tg = h[:, i], labels[i]
        if int(tg.sum()) == 0 or int((~tg).sum()) == 0:
            out_rows.append({"name": nm, "auroc": None, "n_cal": False, "n_cal_half": False,
                             "support": float(tg.mean()), "fires_0p5": float((sc > 0.5).mean()),
                             "fixed": {("%.2f" % c): None for c in CUTS},
                             "why": "no positives or no negatives in this dump"})
            continue
        auc = auroc(sc, tg)
        feas, thr, f1, best, _ = sweep(sc, tg)
        # half-A threshold, half-B scoring (contiguous halves = earlier/later windows)
        half = n_win // 2
        fA, thrA, _, _, _ = sweep(sc, tg, 0, half)
        feasB = False
        if thrA is not None:
            r = pr_at(sc[half:], tg[half:], thrA)
            feasB = bool(r is not None and r[0] >= 0.5 and r[1] >= 0.5)
        fixed: dict = {}
        for c in CUTS:
            r = pr_at(sc, tg, c)
            fixed["%.2f" % c] = None if r is None else {
                "precision": r[0], "recall": r[1], "fires": r[2],
                "names": bool(r[0] >= 0.5 and r[1] >= 0.5)}
        out_rows.append({
            "name": nm, "auroc": auc, "support": float(tg.mean()),
            "negatives": int((~tg).sum()), "positives": int(tg.sum()),
            "fires_0p5": float((sc > 0.5).mean()),
            "n_cal": feas, "best_thr": thr, "best_f1": f1,
            "best_precision": None if best is None else best[0],
            "best_recall": None if best is None else best[1],
            "fires_at_best": None if best is None else best[2],
            "n_cal_half": feasB,
            "fixed": fixed,
        })

    def count_fixed(c):
        k = "%.2f" % c
        return sum(1 for r in out_rows if r["fixed"].get(k) and r["fixed"][k]["names"])

    scored = [r for r in out_rows if r["auroc"] is not None]
    n_cal = sum(1 for r in scored if r["n_cal"])
    n_cal_half = sum(1 for r in scored if r["n_cal_half"])

    # K_half = most names at a single threshold chosen on half A, scored on half B (out-of-sample guard)
    k_half = 0
    if scored:
        cand = sorted(set(np.round(np.array([r["best_thr"] for r in scored if r["best_thr"] is not None]),
                                  6)))
        for c in cand:
            k = 0
            for i, r in enumerate(out_rows):
                if r["auroc"] is None:
                    continue
                rr = pr_at(h[n_win // 2:, i], labels[i, n_win // 2:], c)
                if rr is not None and rr[0] >= 0.5 and rr[1] >= 0.5:
                    k += 1
            k_half = max(k_half, k)

    # G421 void check: this dump's own fires vs the arm's audit fires, on every unit they share
    void_rows = []
    if official_fires:
        for r in out_rows:
            off = official_fires.get(r["name"])
            if off is None:
                continue
            void_rows.append({"name": r["name"], "dump_fires": r["fires_0p5"], "audit_fires": off,
                              "abs_diff": abs(r["fires_0p5"] - off)})
    worst = max((v["abs_diff"] for v in void_rows), default=None)
    # a different window draw explains small differences; the pre-registered tolerance is 1%
    void = bool(worst is not None and worst > a.tolerance)

    summary = {
        "dump": os.path.basename(a.dump),
        "n_windows": int(n_win), "n_concepts": int(n_c),
        "n_scored": len(scored),
        "n_cal": n_cal, "n_cal_half": n_cal_half, "n_cal_at_one_common_cut_halfB": k_half,
        "n_names_fixed": {("%.2f" % c): count_fixed(c) for c in CUTS},
        "void_check": {"compared_units": len(void_rows), "worst_abs_fire_diff": worst,
                       "tolerance": a.tolerance, "VOID": void},
        "units": out_rows,
    }
    with open(a.out, "w") as fh:
        json.dump(summary, fh, indent=1)

    print("dump            : %s  (%d windows x %d concepts, %d scored)" %
          (summary["dump"], n_win, n_c, len(scored)))
    print("n_cal (G421)    : %d of %d   [p>=0.5 and r>=0.5 at the unit's own threshold]" % (n_cal, len(scored)))
    print("n_cal_half      : %d of %d   [threshold chosen on half A, scored on half B]" % (n_cal_half, len(scored)))
    print("one cut, half B : %d of %d   [best single cut from half A]" % (k_half, len(scored)))
    print("n_names fixed   : " + "  ".join("%.2f:%d" % (c, count_fixed(c)) for c in CUTS))
    if void_rows:
        print("void check      : %d units compared, worst |dump - audit| fires = %s (tol %.2f) -> %s" %
              (len(void_rows), "%.5f" % worst if worst is not None else "n/a", a.tolerance,
               "VOID" if void else "ok"))
    print("table written   : %s" % a.out)
    return 3 if void else 0


if __name__ == "__main__":
    sys.exit(main())
