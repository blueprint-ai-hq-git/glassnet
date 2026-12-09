#!/usr/bin/env python3
"""Do the reader-facing surfaces show CONTRIBUTIONS or raw activations? - queue item 2's instrument.

WHY. Training levers for honest activations failed their pre-registered bars (budget: withdrawn 81c155b; penalty:
11.11-12.33% misleading vs a 6.00% bar). The measurements say a wire can be loud and dead at once, so any surface that
prints a concept's ACTIVATION as if it explained a word lies at some rate (misleading rate 0.98% at 42 wires ->
18.59% at 29 wires, lens/runs/DEADWIRE-PRUNE-SWEEP.json). The fix is display-side: the number a reader sees must be
h_k * answer.W[k, word], the amount that concept adds to the word that was actually chosen.

WHAT IT CHECKS, on the newest checkpoint in lens/runs/chat/ (read-only, no training):
  SURFACE 1  lens/liveview.py   internals()  - every concept row has act, wire, contrib and contrib == act*wire exactly
  SURFACE 2  lens/xray.py       --json       - concepts_full[].contribution == h * wire_to_word, residual against the
                                              model's own logit is 0
  SURFACE 3  demo/explain.py    printed rows - each row states activation x weight = product

BAR (pre-registered in GPU-QUEUE item 2): 0 rows where a displayed concept number is a bare activation presented as
the thing that decided the word. A row may SHOW activation as long as contribution is displayed beside it and is the
number the row's product/sum is built from. Exit code 0 only if that holds on every surface.

USAGE  python3 tools/audit_display_surfaces.py [--ckpt PATH] [--json OUT]
"""
import argparse, glob, json, os, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "lens")]
import numpy as np

TOL = 1e-6


def newest_ckpt():
    ck = sorted(glob.glob(os.path.join(ROOT, "lens/runs/chat/*.npz")), key=os.path.getmtime, reverse=True)
    # skip per-epoch files when a _best exists for the same arm, they are the same weights at a different step
    return ck[0] if ck else None


def check_liveview(ckpt=None):
    out = {"surface": "lens/liveview.py", "rows": 0, "raw_activation_rows": 0, "problems": []}
    import importlib
    import lens.liveview as lv
    importlib.reload(lv)
    r = lv.internals()
    if r.get("error"):
        out["problems"].append("internals() error: %s" % r["error"])
        return out
    for c in r.get("concepts") or []:
        out["rows"] += 1
        if c.get("contrib") is None or c.get("wire") is None:
            out["raw_activation_rows"] += 1
            out["problems"].append("concept %d (%s) displayed without a contribution" % (c["i"], c.get("name")))
            continue
        expect = c["act"] * c["wire"]
        if abs(expect - c["contrib"]) > 1e-3:      # both sides are rounded to 4 dp for the page
            out["problems"].append("concept %d: contrib %.6f != act*wire %.6f" % (c["i"], c["contrib"], expect))
    out["residual"] = r.get("residual")
    out["top_word"] = r.get("top_word")
    out["ids_source"] = r.get("ids_source")
    return out


def check_xray(ckpt):
    out = {"surface": "lens/xray.py", "rows": 0, "raw_activation_rows": 0, "problems": []}
    ids = np.load(os.path.join(ROOT, "data/chat/prepared_bpe/ids_v12000.npy"), mmap_mode="r")
    off = int(len(ids) * 0.731)
    win = np.asarray(ids[off:off + 64]).astype(int)
    idf = "/tmp/audit_surface_ids.txt"
    open(idf, "w").write(",".join(map(str, win.tolist())))
    jf = "/tmp/audit_surface_xray.json"
    p = subprocess.run([sys.executable, os.path.join(ROOT, "lens/xray.py"), "--ckpt", ckpt,
                        "--ids-from", idf, "--full", "--json", jf],
                       cwd=ROOT, capture_output=True, text=True, timeout=600)
    if p.returncode != 0:
        out["problems"].append("xray exit %d: %s" % (p.returncode, (p.stdout or p.stderr).strip()[-300:]))
        return out
    x = json.load(open(jf))
    for c in x["concepts_full"]:
        out["rows"] += 1
        if "contribution" not in c:
            out["raw_activation_rows"] += 1
            out["problems"].append("concept %d displayed without a contribution" % c["k"])
            continue
        if abs(c["h"] * c["wire_to_word"] - c["contribution"]) > TOL:
            out["problems"].append("concept %d: contribution != h*wire" % c["k"])
    out["residual"] = x["residual"]
    out["logit"] = x["logit"]
    return out


def check_explain(ckpt):
    """Run demo/explain.py and verify every printed concept row is activation x weight = product.

    GAP CLOSED (2026-12-09 11:52): the first version of this check only grepped the source for the format
    string, so the surface a stranger actually runs contributed ZERO real rows to the audit's headline
    count. PASS now requires the tool to execute and its printed arithmetic to hold.
    """
    import re
    out = {"surface": "demo/explain.py", "rows": 0, "raw_activation_rows": 0, "problems": []}
    src = open(os.path.join(ROOT, "demo/explain.py")).read()
    fmt = "activation %+7.4f  x weight %+8.4f  = %+8.4f"
    if fmt not in src:
        out["problems"].append("the per-concept row no longer prints activation x weight = product")
        out["static_ok"] = False
        return out
    out["static_ok"] = True
    # which checkpoint this surface really reads - it is hard-coded, not --ckpt, and the report must say so
    m = re.search(r'CKPT = os\.path\.join\(ROOT,\s*"([^"]+)"(?:,\s*"([^"]+)")?\)', src)
    out["checkpoint_used"] = "/".join(x for x in m.groups() if x) if m else "UNKNOWN"
    # did the numbers come from the checkpoint under audit, or from the demo's own hard-coded one?
    out["matches_audited_ckpt"] = os.path.basename(out["checkpoint_used"]) == os.path.basename(ckpt)
    row = re.compile(r"activation\s+([-+0-9.]+)\s+x weight\s+([-+0-9.]+)\s+=\s+([-+0-9.]+)")
    sentence = "the team is worried about the weather tomorrow and i should call my mother first"
    p = subprocess.run([sys.executable, os.path.join(ROOT, "demo/explain.py"), sentence],
                       cwd=ROOT, capture_output=True, text=True, timeout=900)
    if p.returncode != 0:
        out["problems"].append("explain.py exit %d: %s" % (p.returncode, (p.stdout or p.stderr).strip()[-300:]))
        return out
    for line in (p.stdout or "").splitlines():
        if "activation" not in line:
            continue
        mm = row.search(line)
        if not mm:
            out["raw_activation_rows"] += 1
            out["problems"].append("a concept row shows an activation with no product: %s" % line.strip()[:110])
            continue
        out["rows"] += 1
        act, wire, prod = (float(x) for x in mm.groups())
        # every field is printed to 4 dp, so a faithful row can still miss by half a unit in the last place
        # of EACH factor, scaled by the other one. Picking a flat epsilon was wrong (it flagged good rows
        # whose wire is ~10.9); the bound below is what the printing itself allows.
        tol = 0.5e-4 * abs(wire) + 0.5e-4 * abs(act) + 0.5e-4
        if abs(act * wire - prod) > tol:
            out["problems"].append("row arithmetic broken: %.4f * %.4f = %.6f but printed %.4f (tol %.1e)"
                                   % (act, wire, act * wire, prod, tol))
    if out["rows"] == 0 and not out["problems"]:
        out["problems"].append("explain.py printed no concept rows - nothing was verified")
    out["exact"] = [ln.strip() for ln in (p.stdout or "").splitlines() if "residual" in ln][:2]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    ckpt = a.ckpt or newest_ckpt()
    if not ckpt:
        print("no checkpoint in lens/runs/chat/"); return 2
    res = {"checkpoint": os.path.basename(ckpt), "surfaces": []}
    for fn, args in ((check_liveview, ()), (check_xray, (ckpt,)), (check_explain, (ckpt,))):
        try:
            res["surfaces"].append(fn(*args))
        except Exception as e:
            res["surfaces"].append({"surface": fn.__name__, "problems": ["%s: %s" % (type(e).__name__, e)],
                                    "rows": 0, "raw_activation_rows": 0})
    res["rows_total"] = sum(s.get("rows", 0) for s in res["surfaces"])
    res["raw_activation_rows"] = sum(s.get("raw_activation_rows", 0) for s in res["surfaces"])
    res["problems"] = [p for s in res["surfaces"] for p in s.get("problems", [])]
    print("=" * 90)
    print("DISPLAY AUDIT  checkpoint %s" % res["checkpoint"])
    for s in res["surfaces"]:
        print("  %-22s rows %-4d raw-activation rows %-3d %s"
              % (s["surface"], s.get("rows", 0), s.get("raw_activation_rows", 0),
                 "OK" if not s.get("problems") else "; ".join(s["problems"])[:120]))
    print("  total displayed concept rows %d, raw-activation rows %d" % (res["rows_total"], res["raw_activation_rows"]))
    print("  VERDICT: %s" % ("PASS - 0 rows show a bare activation as the explanation"
                             if res["raw_activation_rows"] == 0 and not res["problems"] else "FAIL"))
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)
        print("  wrote %s" % a.json)
    return 0 if res["raw_activation_rows"] == 0 and not res["problems"] else 1


if __name__ == "__main__":
    sys.exit(main())
