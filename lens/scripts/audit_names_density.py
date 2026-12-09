#!/usr/bin/env python3
"""Naming audit for a trained chat arm, the way G435/G438/G439 demand it.

WHY THIS EXISTS
  G435 owes three numbers for the CON200 arm (denscon200_s1 @ ep30): held-out ASST (already measured,
  29.90 %), the firing-law intercept b_200, and the PARAMETER-FREE name count n_pf. The trainer's own
  fidelity audit (lens.api.audit) prints AUROC + fires per concept, which is not either of the last two,
  and it uses a fixed 0.5 threshold - a fitted constant, which G438 says may never be printed alone.

WHAT IT MEASURES, on held-out windows only (split == 1), with the model rebuilt from the checkpoint
  1. fires_k   = share of windows where concept k's activation > 0.5 (the shipped constant)
     LOOK     : the shipped-constant count, i.e. what a user sees, no fitting at all.
  2. b (firing law) = intercept of  logit(fires_k) = a * logit(support_k) + b  across the K concepts,
     fitted by least squares on concepts with fires in (0, 1). support_k is the concept module's own
     support = share of TRAIN WINDOWS containing at least one of the concept's tokens (window level,
     the same level as fires). Reports a and b and R^2.
  3. n_pf (parameter-free, G438) = per concept, take the k windows with the highest activation where
     k = that concept's own number of positives; a name counts as CORRECT if precision@k >= 0.5 AND
     lift (precision@k / base_rate) >= 1.25 - the gate registered in PLANS §431.5. Lift alone is not
     the gate: a rare concept clears lift at precision 0.30, i.e. a name that fires mostly wrong.
  4. fitted-half pair (G438 pairing): a threshold fitted on half the windows (Youden J) and scored on
     the other half, printed on the SAME line as n_pf measured on those same halves.
  5. G439 instrument ceiling: how many of the K concepts have >= 30 positives, and which fraction of
     the held-out windows were used.

HONEST LIMITS, printed by the script itself
  * a and b are a CROSS-CONCEPT relationship (one point per concept), not a per-concept identity;
    the project already discarded two attempts to read a single concept's firing off its support.
  * lift >= 1.25 is a bar, not a proof: a concept can pass it at low precision if the concept is rare.
Usage: audit_names_density.py <ckpt.npz> <out.json> [--windows N] [--batch B]
"""
import os
import sys
import json
import argparse

ROOT = os.environ.get("GLASSNET_ROOT") or "/run/media/yahya/HARD DISK 4/GlassNet"
os.environ.setdefault("CHAT_DATA_DIR", os.path.join(ROOT, "data", "chat", "prepared_bpe"))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "lens"))
sys.path.insert(0, os.path.join(ROOT, "lens", "scripts"))
sys.path.insert(0, os.path.join(ROOT, "lens", "runs", "_tmp"))

import numpy as np

import chat_data
import lens
from lens.concepts import Concept


def logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def ols(x, y):
    """Least squares y = a x + b; returns a, b, R^2."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    xm, ym = x.mean(), y.mean()
    sxx = ((x - xm) ** 2).sum()
    if sxx <= 0:
        return float("nan"), float(ym), float("nan")
    a = ((x - xm) * (y - ym)).sum() / sxx
    b = ym - a * xm
    pred = a * x + b
    ss_res = ((y - pred) ** 2).sum()
    ss_tot = ((y - ym) ** 2).sum()
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return float(a), float(b), float(r2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("out")
    ap.add_argument("--windows", type=int, default=4000,
                    help="held-out windows to score (G439 wants this printed; the trainer's own audit uses 4000)")
    ap.add_argument("--batch", type=int, default=256)
    a = ap.parse_args()

    d = chat_data.build()
    ids, vocab, bounds, split = d["ids"], d["vocab"], d["bounds"], d["split"]

    train_mask = np.zeros(len(ids), dtype=bool)
    for j in range(len(bounds) - 1):
        if split[j] == 0:
            train_mask[bounds[j]:bounds[j + 1]] = True

    # concepts are rebuilt from the SAME module the arm trained with, and the module measures each
    # concept's support over TRAIN windows - so the train windows must be built exactly as the
    # trainer built them (sampling at build time, seed 0, cap max(max_windows*2, 300000) = 800,000).
    Xtr, _Ytr, _Str = chat_data.make_windows(ids, bounds, split, 64, which=0,
                                             max_windows=800000, seed=0, return_index=True)
    cs_mod = os.environ.get("TC_CONCEPTS", "chat_concepts_wide_all")
    import importlib
    cmod = importlib.import_module(cs_mod)
    cs, spec = cmod.build(vocab, ids, train_mask, windows=Xtr)
    concepts = [Concept(c["name"], c["ids"], support=c["support"]) for c in cs]
    K = len(concepts)
    log_ = lambda m: print(m, flush=True)
    log_("concepts: %d kept (module %s, floor %s)" % (K, cs_mod, spec.get("min_support")))

    net = lens.Net(vocab=len(vocab), concepts=concepts, d=256, window=64, seed=0,
                   lam_concept=0.6, device="cpu")
    z = np.load(a.ckpt, allow_pickle=True)
    bad = []
    for pt in net.parameters():
        if pt.name not in z.files:
            bad.append((pt.name, "missing from checkpoint"))
            continue
        arr = z[pt.name]
        if tuple(arr.shape) != tuple(pt.data.shape):
            bad.append((pt.name, "shape %s vs model %s" % (arr.shape, pt.data.shape)))
            continue
        pt.data = np.ascontiguousarray(arr)
    if bad:
        log_("PARAMETER LOAD FAILED: %s" % bad)
        sys.exit(2)
    log_("checkpoint %s loaded (%d tensors)" % (os.path.basename(a.ckpt), len(list(net.parameters()))))

    Xva, Yva, Sva = chat_data.make_windows(ids, bounds, split, 64, which=1, return_index=True)
    n_pool = len(Xva)
    n_use = min(a.windows, n_pool)
    # equally spaced, not the first N: the corpus is conversation-ordered, so a prefix is not a sample
    idx = np.linspace(0, n_pool - 1, n_use).round().astype(int)
    X = Xva[idx]
    log_("held-out windows: %d of %d (%.1f %%)" % (n_use, n_pool, 100.0 * n_use / n_pool))

    H = np.empty((n_use, K), dtype=np.float32)
    for s in range(0, n_use, a.batch):
        H[s:s + a.batch] = net.forward_arrays(X[s:s + a.batch])["concepts"]

    rows = []
    for i, c in enumerate(concepts):
        tgt = np.asarray(c.labels(X), bool)
        npos = int(tgt.sum())
        nneg = int((~tgt).sum())
        score = H[:, i].astype(np.float64)
        fires = float((score > 0.5).mean())
        row = {"name": c.name, "support": float(c.support), "holds": npos, "fires": fires}
        if npos == 0 or nneg == 0:
            row.update({"auroc": None, "p_at_k": None, "lift": None, "n_pf_pass": False,
                        "why": "no positives or no negatives in this sample"})
            rows.append(row)
            continue
        order = np.argsort(score, kind="mergesort")
        ranks = np.empty(len(score))
        ranks[order] = np.arange(1, len(score) + 1)
        auroc = float((ranks[tgt].sum() - npos * (npos + 1) / 2.0) / (npos * nneg))
        base = npos / float(n_use)
        top = np.argsort(-score, kind="mergesort")[:npos]          # k = this concept's own positives
        prec = float(tgt[top].mean())
        lift = prec / base if base > 0 else float("nan")
        # the gate this project registered (§431.5): p@k >= 0.5 AND lift >= 1.25. Lift alone is NOT the gate:
        # a rare concept can clear lift with a precision of 0.3, which is a name that fires mostly wrong.
        row.update({"auroc": auroc, "p_at_k": prec, "lift": float(lift),
                    "n_pf_pass": bool(lift >= 1.25 and prec >= 0.5), "why": ""})
        rows.append(row)

    measurable = [r for r in rows if r["holds"] >= 30]
    n_pf = sum(1 for r in measurable if r.get("n_pf_pass"))
    shipped = sum(1 for r in rows if r["fires"] > 0.5 and r["auroc"] is not None
                  and r["auroc"] >= 0.55 and r["fires"] >= 0.02)
    shipped_loose = sum(1 for r in rows if r["fires"] >= 0.02 and r["auroc"] is not None
                        and r["auroc"] >= 0.55)

    # fitted-half pair (G438): fit Youden J on half A, score the count on half B; and n_pf on B alone
    h2 = n_use // 2
    A, B = slice(0, h2), slice(h2, n_use)
    fitted_half = 0
    npf_halfB = 0
    half_rows = []          # G438: both counts must share one denominator, so keep per-concept B numbers
    for i, c in enumerate(concepts):
        tgt = np.asarray(c.labels(X), bool)
        sc = H[:, i].astype(np.float64)
        ta, sa = tgt[A], sc[A]
        tb = tgt[B]
        if ta.sum() == 0 or (~ta).sum() == 0 or tb.sum() == 0:
            continue
        # threshold that maximises Youden J on half A
        cand = np.unique(sa)
        best_t, best_j = None, -1.0
        for t in cand:
            f = sa > t
            tpr = (f & ta).sum() / ta.sum()
            fpr = (f & ~ta).sum() / (~ta).sum()
            j = tpr - fpr
            if j > best_j:
                best_j, best_t = j, t
        fb = sc[B] > best_t
        nfire = int(fb.sum())
        if nfire > 0 and (fb & tb).sum() / nfire > 0.5 and (fb & tb).sum() / max(1, tb.sum()) > 0:
            pass  # definition below is the project's own: a name counts if AUROC on B >= 0.55
        order = np.argsort(sc[B], kind="mergesort")
        ranks = np.empty(len(tb))
        ranks[order] = np.arange(1, len(tb) + 1)
        npb, nnb = int(tb.sum()), int((~tb).sum())
        if npb > 0 and nnb > 0:
            au_b = float((ranks[tb].sum() - npb * (npb + 1) / 2.0) / (npb * nnb))
            fit_ok = bool(au_b >= 0.55 and (int(fb.sum()) / float(len(tb))) >= 0.02)
            if fit_ok:
                fitted_half += 1
            sb = sc[B]
            topb = np.argsort(-sb, kind="mergesort")[:npb]
            lift_b = float(tb[topb].mean()) / (npb / float(len(tb)))
            pf_ok = bool(lift_b >= 1.25 and float(tb[topb].mean()) >= 0.5)
            if pf_ok:
                npf_halfB += 1
            half_rows.append({"name": c.name, "positives_halfB": npb, "fitted": fit_ok,
                              "n_pf": pf_ok, "auroc_halfB": au_b, "lift_halfB": float(lift_b)})

    sup = np.array([r["support"] for r in rows], float)
    fir = np.array([r["fires"] for r in rows], float)
    ok = (fir > 0) & (fir < 1) & (sup > 0)
    slope, intercept, r2 = ols(logit(sup[ok]), logit(fir[ok]))

    # the SAME denominator for the G438 pair: concepts that clear >= 30 positives ON HALF B
    hb30 = [r for r in half_rows if r["positives_halfB"] >= 30]
    fitted_half30 = sum(1 for r in hb30 if r["fitted"])
    npf_halfB30 = sum(1 for r in hb30 if r["n_pf"])

    res = {
        "ckpt": a.ckpt, "ckpt_bytes": os.path.getsize(a.ckpt),
        "concept_module": cs_mod, "K_concepts": K,
        "windows_used": n_use, "windows_pool": n_pool,
        "fraction_of_heldout_used": n_use / float(n_pool),
        "concepts_with_30plus_positives": len(measurable),        # G439 ceiling
        "count_shipped_constant_0.5": shipped_loose,
        "count_fitted_half_then_scored_other_half": fitted_half,
        "count_parameter_free_lift1.25_p_at_k": n_pf,             # G438 headline
        "count_parameter_free_halfB": npf_halfB,
        # G438 pairing on ONE denominator (>= 30 positives on half B), which is the printable pair
        "paired_halfB": {"concepts_30plus_positives_halfB": len(hb30),
                         "count_fitted_on_A_scored_on_B": fitted_half30,
                         "count_parameter_free_p_at_k": npf_halfB30},
        "firing_law": {"slope": slope, "intercept_b": intercept, "r2": r2, "n_concepts_fit": int(ok.sum())},
        "windows_note": "equally spaced over the held-out split, not a prefix",
        "limit": "support and fires are both window-level; slope/intercept are cross-concept (one point per concept), not per-concept identities",
        "rows": rows,
    }
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=2)

    log_("=" * 88)
    log_("NAMES on %d held-out windows (%.1f %% of %d), %d/%d concepts have >= 30 positives"
         % (n_use, 100.0 * n_use / n_pool, n_pool, len(measurable), K))
    log_("  shipped constant 0.5      : %d of %d" % (shipped_loose, K))
    log_("  fitted on half, scored on the other half: %d   |   parameter-free p@k lift>=1.25 on half B: %d"
         % (fitted_half, npf_halfB))
    log_("  PARAMETER-FREE p@k lift>=1.25 (full): %d of %d concepts with >=30 positives (%d total)"
         % (n_pf, len(measurable), K))
    log_("  G438 PAIR on one denominator (%d concepts with >=30 positives on half B): fitted on A %d, parameter-free %d"
         % (len(hb30), fitted_half30, npf_halfB30))
    log_("  firing law logit(fires) = %.4f * logit(support) + %.4f   R^2 %.3f  (n=%d)"
         % (slope, intercept, r2, int(ok.sum())))
    log_("  wrote %s" % a.out)


if __name__ == "__main__":
    main()
