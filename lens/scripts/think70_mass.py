#!/usr/bin/env python3
"""MASS70 (PLANS.md round 70, C2 rank 2): is `b` a routing quantity?

For every chat arm with both `*_best.npz` and `*_replies.json`, per unit:
    row L1 mass   sum_k |W_k|          (answer.W row k, over the vocabulary)
    row max       max  |W_k|
    row nnz       count |W_k| > 0
    support       fraction of windows containing the unit's word list
    fires         fraction of windows on which the unit fires
    f             fires / support        (the measured firing ratio)

support is recovered from the arm's own audit rows without a forward pass:
    precision = TP / fires,  recall = TP / support
    =>  support = precision * fires / recall
which is exact for the audit's definitions (both are fractions of the same n windows).

Then: Spearman(mass, f) within each arm over scored units, and a pooled fit of the arm's
own b against its mean row mass, where b comes from an OLS of logit(fires) on logit(support)
across the arm's units -- the same fit PLANS 419.3 reports, recomputed here from artefacts
so nothing is quoted from a table (G427).

No forward pass, no model object, no GPU. Writes JSON only.

    python3 lens/scripts/think70_mass.py --out lens/runs/THINK70-MASS.json
"""
import argparse
import glob
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CHAT = os.path.join(ROOT, "lens", "runs", "chat")
EPS = 1e-4


def rankdata(x):
    """Average ranks, 1-based (ties share the mean rank)."""
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=float)
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and x[order[j + 1]] == x[order[i]]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return ranks


def spearman(a, b):
    if len(a) < 3:
        return None
    ra, rb = rankdata(a), rankdata(b)
    ra -= ra.mean()
    rb -= rb.mean()
    den = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return None if den == 0 else float((ra * rb).sum() / den)


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), EPS, 1.0 - EPS)
    return np.log(p / (1.0 - p))


def ols_slope(x, y):
    if len(x) < 3:
        return None, None, 0
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    xm, ym = x.mean(), y.mean()
    sxx = ((x - xm) ** 2).sum()
    if sxx == 0:
        return None, None, len(x)
    slope = float(((x - xm) * (y - ym)).sum() / sxx)
    intercept = float(ym - slope * xm)
    pred = slope * x + intercept
    ss_res = float(((y - pred) ** 2).sum())
    ss_tot = float(((y - ym) ** 2).sum())
    r2 = None if ss_tot == 0 else 1.0 - ss_res / ss_tot
    return slope, r2, len(x)


def arm_name(path):
    return os.path.basename(path).replace("_best.npz", "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chat-dir", default=CHAT)
    ap.add_argument("--out", default=os.path.join(ROOT, "lens", "runs", "THINK70-MASS.json"))
    args = ap.parse_args()

    arms = []
    for npz_path in sorted(glob.glob(os.path.join(args.chat_dir, "*_best.npz"))):
        name = arm_name(npz_path)
        rep_path = os.path.join(args.chat_dir, name + "_replies.json")
        if not os.path.exists(rep_path):
            continue

        with np.load(npz_path, allow_pickle=True) as z:
            if "answer.W" not in z.files:
                continue
            W = np.asarray(z["answer.W"], dtype=np.float64)
        audit = json.load(open(rep_path))
        rows = (audit.get("audit") or {}).get("concepts") or []

        per_unit = []
        for k, r in enumerate(rows):
            if k >= W.shape[0]:
                break
            row = W[k]
            mass = float(np.abs(row).sum())
            mx = float(np.abs(row).max()) if row.size else 0.0
            nnz = int((row != 0).sum())
            fires = r.get("fires")
            prec = r.get("precision")
            rec = r.get("recall")
            support = None
            if fires and prec is not None and rec not in (None, 0):
                support = float(prec * fires / rec)
            f = None
            if support and support > 0 and fires is not None:
                f = float(fires / support)
            per_unit.append({
                "name": r.get("name"),
                "mass": mass, "row_max": mx, "nnz": nnz,
                "fires": fires, "precision": prec, "recall": rec,
                "support": support, "f": f,
                "pass": bool(r.get("pass")),
            })

        sel = [u for u in per_unit if u["f"] is not None and u["support"] is not None
               and 0.0 < u["fires"] < 1.0 and 0.0 < u["support"] < 1.0]
        rho_mass = spearman([u["mass"] for u in sel], [u["f"] for u in sel])
        rho_max = spearman([u["row_max"] for u in sel], [u["f"] for u in sel])
        rho_nnz = spearman([u["nnz"] for u in sel], [u["f"] for u in sel])
        b, r2, n_fit = ols_slope(logit([u["support"] for u in sel]),
                               logit([u["fires"] for u in sel]))
        a_int = None
        if b is not None:
            xs = logit([u["support"] for u in sel])
            ys = logit([u["fires"] for u in sel])
            a_int = float(ys.mean() - b * xs.mean())

        arms.append({
            "arm": name,
            "n_units_rows": len(rows),
            "n_scored": len(sel),
            "v_per_row": int(W.shape[1]) if W.ndim == 2 else None,
            "mean_row_mass": float(np.mean([u["mass"] for u in per_unit])) if per_unit else None,
            "median_row_mass": float(np.median([u["mass"] for u in per_unit])) if per_unit else None,
            "mean_row_max": float(np.mean([u["row_max"] for u in per_unit])) if per_unit else None,
            "mean_nnz": float(np.mean([u["nnz"] for u in per_unit])) if per_unit else None,
            "spearman_mass_f": rho_mass,
            "spearman_rowmax_f": rho_max,
            "spearman_nnz_f": rho_nnz,
            "b": b, "intercept": a_int, "r2": r2, "n_fit": n_fit,
            "n_name_pass": int(sum(1 for u in per_unit if u["pass"])),
            "units": per_unit,
        })

    # pooled: b against mean row mass (one point per arm)
    fit = [a for a in arms if a["b"] is not None]
    pooled = {
        "n_arms": len(fit),
        "mean_row_mass": [a["mean_row_mass"] for a in fit],
        "b": [a["b"] for a in fit],
        "arms": [a["arm"] for a in fit],
        "spearman_mass_b": spearman([a["mean_row_mass"] for a in fit], [a["b"] for a in fit]),
    }
    rhos = [a["spearman_mass_f"] for a in fit if a["spearman_mass_f"] is not None]
    summary = {
        "n_arms": len(arms),
        "n_arms_fitted": len(fit),
        "arms_rho_ge_0p50": int(sum(1 for r in rhos if r >= 0.50)),
        "arms_rho_le_0p20": int(sum(1 for r in rhos if r <= 0.20)),
        "median_rho_mass_f": float(np.median(rhos)) if rhos else None,
        "min_rho": float(min(rhos)) if rhos else None,
        "max_rho": float(max(rhos)) if rhos else None,
    }
    out = {
        "spec": "PLANS.md round 70, C2 (MASS70); G423 conditional on this file",
        "support_definition": "support = precision * fires / recall, from the arm's own audit rows",
        "b_definition": "OLS slope of logit(fires) on logit(support) over scored units",
        "summary": summary,
        "pooled": pooled,
        "arms": sorted(arms, key=lambda a: (a["mean_row_mass"] is None, a["mean_row_mass"] or 0)),
    }
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=1)

    print("arms with weights+audit : %d" % summary["n_arms"])
    print("%-22s %10s %10s %8s %6s %6s %6s %8s" %
          ("arm", "mean_mass", "b", "R2", "rho_m", "rho_x", "rho_n", "names"))
    for a in out["arms"]:
        print("%-22s %10.3f %10.3f %8.3f %6.2f %6.2f %6.2f %8d" % (
            a["arm"], a["mean_row_mass"] or 0.0, a["b"] if a["b"] is not None else float("nan"),
            a["r2"] or 0.0, a["spearman_mass_f"] or 0.0, a["spearman_rowmax_f"] or 0.0,
            a["spearman_nnz_f"] or 0.0, a["n_name_pass"]))
    print("rho>=0.50 in %d arms, rho<=0.20 in %d arms, median rho %.3f"
          % (summary["arms_rho_ge_0p50"], summary["arms_rho_le_0p20"],
             summary["median_rho_mass_f"] or float("nan")))
    print("pooled Spearman(mean mass, b) = %s over %d arms"
          % (pooled["spearman_mass_b"], pooled["n_arms"]))
    print("written: %s" % args.out)


if __name__ == "__main__":
    main()
