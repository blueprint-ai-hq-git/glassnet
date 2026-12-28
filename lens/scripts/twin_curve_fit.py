#!/usr/bin/env python3
"""twin_curve_fit.py - read-only EXTRAPOLATION of the twin vs glass 100M val curves.

Reads lens/runs/TWIN-VS-GLASS-CURVE.json (48 matched held-out val points, steps 249..11999)
and fits two simple forms to each arm:
  A) log-linear: CE(n) = a + b*ln(n)
  B) power-law : CE(n) = c + a*n^-e   (e grid-searched, a and c solved by least squares)
Fits are made on two windows (all 48 points, and steps >= 2499 = last 40 points) so the
extrapolation is not driven by the first 1000 steps.
Outputs lens/runs/TWIN-CURVE-FIT.json.

THIS IS AN EXTRAPOLATION, NOT A MEASUREMENT. The gate stays twin_verdict.py.
"""
import json, math
import numpy as np

CURVE = "lens/runs/TWIN-VS-GLASS-CURVE.json"
OUT = "lens/runs/TWIN-CURVE-FIT.json"

d = json.load(open(CURVE))
rows = d["rows"]
n = np.array([r["step"] + 1 for r in rows], dtype=float)   # step index as n
g = np.array([r["glass_ce"] for r in rows], dtype=float)
t = np.array([r["twin_ce"] for r in rows], dtype=float)


def fit_loglin(nn, y):
    X = np.column_stack([np.ones_like(nn), np.log(nn)])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    pred = X @ coef
    return {"a": float(coef[0]), "b": float(coef[1]),
            "rmse": float(np.sqrt(np.mean((pred - y) ** 2)))}


def eval_loglin(f, nn):
    return f["a"] + f["b"] * math.log(nn)


def fit_power(nn, y):
    best = None
    for e in np.linspace(0.05, 2.0, 196):
        x = nn ** (-e)
        X = np.column_stack([np.ones_like(x), x])
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        pred = X @ coef
        sse = float(np.sum((pred - y) ** 2))
        if best is None or sse < best[0]:
            best = (sse, float(np.exp(-e)) if False else float(e), coef)
    sse, e, coef = best
    return {"c": float(coef[0]), "a": float(coef[1]), "e": e,
            "rmse": float(math.sqrt(sse / len(y)))}


def eval_power(f, nn):
    return f["c"] + f["a"] * nn ** (-f["e"])


def fit_arm(nn, y):
    return {"loglin": fit_loglin(nn, y), "power": fit_power(nn, y)}


def xover(fg, ft, kind, n_start, n_hi=1_000_000):
    """smallest n >= n_start where glass fitted CE <= twin fitted CE, else None"""
    ef = eval_loglin if kind == "loglin" else eval_power
    prev = None
    for n_ in np.geomspace(n_start, n_hi, 2000):
        diff = ef(fg, n_) - ef(ft, n_)
        if prev is not None and prev > 0 and diff <= 0:
            return float(n_)
        prev = diff
    return None

out = {"inputs": {"curve": CURVE, "n_points": len(rows)}, "windows": {}}
for wname, mask in (("all_48", np.ones(len(rows), bool)), ("steps_ge_2499", n >= 2500)):
    nn, gg, tt = n[mask], g[mask], t[mask]
    fg, ft = fit_arm(nn, gg), fit_arm(nn, tt)
    rec = {
        "n_points": int(mask.sum()),
        "fit_glass": fg, "fit_twin": ft,
        "observed_last": {"step": int(nn[-1] - 1), "glass": float(gg[-1]), "twin": float(tt[-1]),
                          "delta": float(tt[-1] - gg[-1])},
        "extrapolated": {},
    }
    for kind in ("loglin", "power"):
        ef_g = eval_loglin if kind == "loglin" else eval_power
        ex = {}
        for target in (12000, 24000, 48000, 96000):
            gv = ef_g(fg[kind], target); tv = ef_g(ft[kind], target)
            ex[str(target)] = {"glass": round(gv, 4), "twin": round(tv, 4),
                               "delta_twin_minus_glass": round(tv - gv, 4)}
        xo = xover(fg[kind], ft[kind], kind, int(nn[-1]))
        rec["extrapolated"][kind] = {"curve": ex, "crossing_n": xo}
    out["windows"][wname] = rec

json.dump(out, open(OUT, "w"), indent=1)
print(json.dumps(out, indent=1))
