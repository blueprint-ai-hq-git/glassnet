#!/usr/bin/env python3
"""twin_curve_check.py - 2026-12-28.

Interim, read-only check of the PLAIN CONTROL TWIN against its glass reference
at MATCHED held-out val steps. No gate is decided here: the pre-registered gate
is lens/scripts/twin_verdict.py on the twin's best.pt. This only reports where
the twin's held-out chat CE stands relative to roll-CLEAN-100M at the same step.

Sources:
  glass reference: lens/runs/clean_sft.log  (VAL step N | held-out chat CE X)
                   cross-checked against roll-CLEAN-100M/speak_meta.json "hist"
  twin          : lens/runs/twin_sft.log    (same VAL line format)
Output: lens/runs/TWIN-VS-GLASS-CURVE.json + human report on stdout.
"""
import json
import os
import re

ROOT = "/run/media/yahya/HARD DISK 4/GlassNet"
VAL = re.compile(r"VAL step (\d+) \| held-out chat CE ([0-9.]+) \| best ([0-9.]+)")


def parse(path):
    out = {}
    with open(path, errors="replace") as fh:
        for line in fh:
            m = VAL.search(line)
            if m:
                out[int(m.group(1))] = float(m.group(2))
    return out


def main():
    glass = parse(os.path.join(ROOT, "lens/runs/clean_sft.log"))
    twin = parse(os.path.join(ROOT, "lens/runs/twin_sft.log"))
    meta = json.load(open(os.path.join(ROOT, "lens/runs/roll-CLEAN-100M/speak_meta.json")))
    hist = {int(s): v for s, v in meta.get("hist", []) if int(s) >= 0}
    # cross-check the two glass sources
    mism = [s for s in hist if s in glass and abs(glass[s] - hist[s]) > 1e-4]

    rows = []
    for step in sorted(set(glass) & set(twin)):
        rows.append({"step": step, "glass_ce": round(glass[step], 4),
                     "twin_ce": round(twin[step], 4),
                     "twin_minus_glass": round(twin[step] - glass[step], 4)})
    best_glass = meta.get("best_val")
    twin_steps = sorted(twin)
    last_step = twin_steps[-1] if twin_steps else None
    twin_best = min(twin.values()) if twin else None

    res = {
        "glass_log": "lens/runs/clean_sft.log",
        "twin_log": "lens/runs/twin_sft.log",
        "glass_val_points": len(glass),
        "twin_val_points": len(twin),
        "glass_hist_crosscheck_mismatches": len(mism),
        "matched_points": len(rows),
        "glass_best_val_final": best_glass,
        "twin_last_val_step": last_step,
        "twin_last_val_ce": twin.get(last_step) if last_step is not None else None,
        "twin_best_val_so_far": twin_best,
        "last_delta_twin_minus_glass": rows[-1]["twin_minus_glass"] if rows else None,
        "mean_delta_twin_minus_glass": (round(sum(r["twin_minus_glass"] for r in rows) / len(rows), 4) if rows else None),
        "rows": rows,
        "note": "interim curve check only; the gate is twin_verdict.py on best.pt",
    }
    with open(os.path.join(ROOT, "lens/runs/TWIN-VS-GLASS-CURVE.json"), "w") as fh:
        json.dump(res, fh, indent=1)

    print(f"glass val points {len(glass)}  twin val points {len(twin)}  matched {len(rows)}  "
          f"glass hist mismatches {len(mism)}")
    print(f"{'step':>7} {'glass':>8} {'twin':>8} {'twin-glass':>11}")
    for r in rows:
        print(f"{r['step']:>7} {r['glass_ce']:>8.4f} {r['twin_ce']:>8.4f} {r['twin_minus_glass']:>+11.4f}")
    if rows:
        print(f"mean delta twin-glass {res['mean_delta_twin_minus_glass']:+.4f}, "
              f"last delta {res['last_delta_twin_minus_glass']:+.4f} at step {rows[-1]['step']}")
    print(f"twin best_val so far {twin_best} at step {last_step}; glass final best {best_glass}")


if __name__ == "__main__":
    main()
