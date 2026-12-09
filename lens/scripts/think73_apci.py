#!/usr/bin/env python3
"""think73_apci.py - C1 of PLANS.md round 73 (section 439): average precision plus an honest interval.

WHY THIS EXISTS
  The name gate this project registered (PLANS 431.5: precision@k >= 0.5 AND lift >= 1.25, k = the
  concept's own positives) is a threshold on a point estimate, and at k = 30 its 95 % Wilson interval
  is about +-0.18, so a two-arm comparison can be quoted as 24 against 19 while supporting neither
  (PLANS 437.7). This script replaces the point gate with AVERAGE PRECISION, which uses the whole
  ranking rather than the top-k cut, and puts a block bootstrap interval on it.

WHAT IT MEASURES, from dumps only (think70_dump.py output: h, labels, names, fires) - no model load
  1. positives and base rate per concept, and the k = positives cut the old gate uses.
  2. p@k, lift and the 431.5 pass flag, printed BEFORE any AP - the run is VOID unless the floored
     counts 19 of 25 (matched arm) and 24 of 25 (sparse arm) reproduce here.
  3. AP per concept = sum over the positives' ranks of precision at that rank / n_positives.
  4. A 95 % block bootstrap interval on AP: the 4,000 windows are cut into contiguous blocks of 64
     starting every 32 windows (so consecutive blocks overlap by 32), and each replicate draws
     --blocks blocks with replacement. Blocks, not windows, because adjacent windows share tokens
     and conversation text, so an i.i.d. window bootstrap would understate the interval.
     The unblocked (point) AP is printed beside the interval so a reader can see whether blocking
     moved the estimate.
  5. G443: Wilson interval on p@k on the same line as every verdict at k < 100.
  6. G444: name counts by positives bucket (30-59 / 60-119 / 120-299 / 300+), never only "x of N".

Usage:
  python3 lens/scripts/think73_apci.py --dump lens/runs/THINK70-MATCH.npz \
      --dump2 lens/runs/THINK70-SPARSE-ep30.npz --blocks 63 --boot 2000 \
      --out lens/runs/THINK73-APCI.json
"""
import argparse
import json
import os
import sys

import numpy as np

BUCKETS = [(30, 59), (60, 119), (120, 299), (300, 10 ** 9)]


def ap_at(score, tgt):
    """Average precision: mean of precision at each positive rank (ties broken by mergesort order)."""
    npos = int(tgt.sum())
    if npos == 0:
        return float("nan")
    order = np.argsort(-score, kind="mergesort")
    t = tgt[order]
    hits = np.cumsum(t)
    ranks = np.arange(1, len(t) + 1)
    prec = hits / ranks
    return float(prec[t].sum() / npos)


def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def block_index(n, block, stride, nblocks, rng):
    starts = np.arange(0, max(1, n - block + 1), stride)
    pick = rng.integers(0, len(starts), size=nblocks)
    idx = np.concatenate([np.arange(starts[j], starts[j] + block) for j in pick])
    return idx[idx < n]


def arm(path, boot, nblocks, block, stride, seed):
    z = np.load(path, allow_pickle=True)
    h, labels = z["h"], z["labels"].astype(bool)
    names = [str(s) for s in z["names"]]
    n, K = h.shape
    rng = np.random.default_rng(seed)

    # shared resamples: concepts on the same windows are correlated, so one index set per replicate
    resamples = [block_index(n, block, stride, nblocks, rng) for _ in range(boot)]

    rows = []
    for i in range(K):
        tgt = labels[i]
        npos = int(tgt.sum())
        score = h[:, i].astype(np.float64)
        base = npos / float(n)
        row = {"name": names[i], "positives": npos, "base_rate": base}
        if npos == 0 or npos == n:
            row.update({"ap": None, "p_at_k": None, "lift": None, "n_pf_pass": False,
                        "why": "no positives or no negatives"})
            rows.append(row)
            continue
        top = np.argsort(-score, kind="mergesort")[:npos]
        prec = float(tgt[top].mean())
        lift = prec / base
        lo, hi = wilson(int(tgt[top].sum()), npos)
        row.update({"ap": ap_at(score, tgt), "p_at_k": prec, "lift": float(lift),
                    "p_at_k_wilson95": [lo, hi],
                    "n_pf_pass": bool(prec >= 0.5 and lift >= 1.25), "why": ""})
        boots = np.empty(boot, dtype=np.float64)
        for b, idx in enumerate(resamples):
            tb = tgt[idx]
            if tb.sum() == 0:
                boots[b] = np.nan
            else:
                boots[b] = ap_at(score[idx], tb)
        boots = boots[~np.isnan(boots)]
        if len(boots) >= 100:
            row["ap_ci95"] = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
            row["boot_ok"] = int(len(boots))
        else:
            row["ap_ci95"] = None
            row["boot_ok"] = int(len(boots))
        rows.append(row)

    meas = [r for r in rows if r["positives"] >= 30 and r.get("ap") is not None]
    return {"path": path, "n_windows": n, "n_concepts": K, "rows": rows,
            "n_measurable": len(meas),
            "n_pf_pass": sum(1 for r in meas if r["n_pf_pass"]),
            "median_ap": float(np.median([r["ap"] for r in meas])) if meas else None}


def bucket_of(npos):
    for lo, hi in BUCKETS:
        if lo <= npos <= hi:
            return "%d-%d" % (lo, hi) if hi < 10 ** 9 else "%d+" % lo
    return "<30"


def compare(A, B, log):
    byA = {r["name"]: r for r in A["rows"]}
    byB = {r["name"]: r for r in B["rows"]}
    shared = [n for n in byA if n in byB and byA[n]["positives"] >= 30
              and byA[n].get("ap") is not None and byB[n].get("ap_ci95")]
    disjoint, agree_hi, low = [], [], []
    table = []
    for n in shared:
        ra, rb = byA[n], byB[n]
        a_lo, a_hi = ra["ap_ci95"]
        b_lo, b_hi = rb["ap_ci95"]
        dis = (a_lo > b_hi) or (b_lo > a_hi)
        if dis:
            disjoint.append(n)
        if ra["positives"] >= 300:
            agree_hi.append((n, dis))
        if 30 <= ra["positives"] < 120:
            low.append((n, dis))
        table.append({"name": n, "positives": ra["positives"], "bucket": bucket_of(ra["positives"]),
                      "ap_matched": ra["ap"], "ap_matched_ci": ra["ap_ci95"],
                      "ap_sparse": rb["ap"], "ap_sparse_ci": rb["ap_ci95"], "disjoint": bool(dis)})
    table.sort(key=lambda r: -r["positives"])
    log("%-38s %6s %-8s %8s %8s %9s %9s %s" %
        ("concept", "pos", "bucket", "AP-match", "AP-spars", "p@k-match", "p@k-spars", "disjoint"))
    for r in table:
        log("%-38s %6d %-8s %8.3f %8.3f %9.3f %9.3f %s" %
            (r["name"][:38], r["positives"], r["bucket"], r["ap_matched"], r["ap_sparse"],
             byA[r["name"]]["p_at_k"], byB[r["name"]]["p_at_k"], "YES" if r["disjoint"] else ""))
    return {"n_shared_measurable": len(shared), "disjoint": disjoint,
            "n_disjoint": len(disjoint), "n_disjoint_below120": sum(1 for _, d in low if d),
            "n_below120": len(low), "n_disjoint_300plus": sum(1 for _, d in agree_hi if d),
            "n_300plus": len(agree_hi), "table": table}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True)
    ap.add_argument("--dump2", required=True)
    ap.add_argument("--blocks", type=int, default=63,
                    help="blocks drawn per bootstrap replicate (each 64 windows long, stride 32)")
    ap.add_argument("--block-len", type=int, default=64)
    ap.add_argument("--stride", type=int, default=32)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    log = lambda m: print(m, flush=True)

    log("=== THINK73 AP-CI (PLANS 439 C1) ===")
    A = arm(a.dump, a.boot, a.blocks, a.block_len, a.stride, a.seed)
    B = arm(a.dump2, a.boot, a.blocks, a.block_len, a.stride, a.seed + 1)

    # VOID CHECK FIRST: the floored p@k counts the registered gate produces must reproduce.
    log("VOID CHECK - floored p@k counts (PLANS 431.5: p@k >= 0.5 AND lift >= 1.25, k = positives):")
    for tag, R, want in (("matched", A, 19), ("sparse", B, 24)):
        log("  %-8s %2d of %2d measurable  (must be %d)  %s" %
            (tag, R["n_pf_pass"], R["n_measurable"], want,
             "REPRODUCED" if R["n_pf_pass"] == want and R["n_measurable"] == 25 else "MISMATCH -> VOID"))
    ok = (A["n_pf_pass"], A["n_measurable"]) == (19, 25) and (B["n_pf_pass"], B["n_measurable"]) == (24, 25)

    for tag, R in (("MATCHED", A), ("SPARSE", B)):
        log("\n--- %s arm: %s  windows=%d concepts=%d median AP=%.4f ---" %
            (tag, os.path.basename(R["path"]), R["n_windows"], R["n_concepts"], R["median_ap"]))
        log("%-38s %6s %7s %8s %-17s %7s %7s %s" %
            ("concept", "pos", "p@k", "lift", "p@k Wilson95", "AP", "AP 95% boot", "gate"))
        for r in sorted(R["rows"], key=lambda r: -r["positives"]):
            if r.get("ap") is None:
                log("%-38s %6d  (unmeasurable: %s)" % (r["name"][:38], r["positives"], r["why"]))
                continue
            ci = r["ap_ci95"]
            log("%-38s %6d %7.3f %8.3f [%.3f,%.3f]   %7.3f [%.3f,%.3f] %s" %
                (r["name"][:38], r["positives"], r["p_at_k"], r["lift"],
                 r["p_at_k_wilson95"][0], r["p_at_k_wilson95"][1],
                 r["ap"], ci[0] if ci else float("nan"), ci[1] if ci else float("nan"),
                 "pass" if r["n_pf_pass"] else "-"))

    cmp_ = compare(A, B, log)
    log("\n=== G440 INPUTS ===")
    log("measurable concepts shared: %d" % cmp_["n_shared_measurable"])
    log("disjoint 95%% AP intervals: %d  (below 120 positives: %d of %d)  (>=300: %d of %d)" %
        (cmp_["n_disjoint"], cmp_["n_disjoint_below120"], cmp_["n_below120"],
         cmp_["n_disjoint_300plus"], cmp_["n_300plus"]))
    log("disjoint list: %s" % ", ".join(cmp_["disjoint"]) if cmp_["disjoint"] else "disjoint list: none")

    # G444: never only "x of N" - bucket the name counts
    log("\nG444 buckets (n_pf_pass / measurable per bucket):")
    buck = {}
    for r in A["rows"]:
        b = bucket_of(r["positives"])
        d = buck.setdefault(b, {"n": 0, "pass": 0, "pass_sparse": 0})
        d["n"] += 1
        d["pass"] += int(bool(r.get("n_pf_pass")))
        rb = {x["name"]: x for x in B["rows"]}.get(r["name"])
        d["pass_sparse"] += int(bool(rb and rb.get("n_pf_pass")))
    for lo, hi in BUCKETS:
        b = "%d-%d" % (lo, hi) if hi < 10 ** 9 else "%d+" % lo
        if b in buck:
            log("  %-8s matched %d/%d   sparse %d/%d" % (b, buck[b]["pass"], buck[b]["n"],
                                                         buck[b]["pass_sparse"], buck[b]["n"]))

    out = {"void_check": {"reproduced": bool(ok), "matched": [A["n_pf_pass"], A["n_measurable"]],
                          "sparse": [B["n_pf_pass"], B["n_measurable"]], "want": [[19, 25], [24, 25]]},
           "boot": {"blocks_drawn": a.blocks, "block_len": a.block_len, "stride": a.stride,
                    "replicates": a.boot},
           "matched": {k: A[k] for k in ("path", "n_windows", "n_concepts", "n_measurable",
                                         "n_pf_pass", "median_ap")},
           "sparse": {k: B[k] for k in ("path", "n_windows", "n_concepts", "n_measurable",
                                        "n_pf_pass", "median_ap")},
           "rows_matched": A["rows"], "rows_sparse": B["rows"],
           "comparison": cmp_, "buckets": buck}
    with open(a.out, "w") as fh:
        json.dump(out, fh, indent=1)
    log("\nwrote %s" % a.out)
    return 0 if ok else 3


if __name__ == "__main__":
    sys.exit(main())
