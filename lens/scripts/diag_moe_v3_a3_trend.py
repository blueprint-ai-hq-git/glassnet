#!/usr/bin/env python3
"""Read-only trend + projection check of MOE-V3 b08 arm A3 (A2 resumed, lr 1e-2).

One question: A3 is past step 26k of 30000 - is it still descending, and what does
the recent slope project to at the end of the arm (step 29999)?  Reads the train log
and xray.jsonl only; writes one report file.  CPU-only, safe at nice 19 ionice 3.
"""
import json
import math
import re
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOG = ROOT / "part2/runs/moe_v3_b08_a3_train.log"
LOG_A2 = ROOT / "part2/runs/moe_v3_b08_a2_train.log"
XRAY = ROOT / "lens/runs/roll-MOE-V3B08-A3/xray.jsonl"
OUT = ROOT / "lens/runs/MOE-V3B08A3-TREND.txt"
END_STEP = 29999


def ols(xs, ys):
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0, my
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den
    return b, my - b * mx


def main() -> int:
    out = []

    def p(s=""):
        out.append(s)
        print(s)

    p("MOE-V3 b08 A3 (resumed from A2, lr 1e-2) trend - read-only")
    p(f"source: {LOG.relative_to(ROOT)}")
    if not LOG.exists():
        p("MISSING LOG")
        return 2
    txt = LOG.read_text(errors="replace")

    bad = re.findall(r"(?i)\b(nan|inf|traceback|error)\b", txt)
    p(f"nan/inf/error tokens in log: {len(bad)}")

    vals = [(int(m.group(1)), float(m.group(2)))
            for m in re.finditer(r"VAL step (\d+) \| val_ce ([\d.]+)", txt)]
    if not vals:
        p("no VAL lines yet")
        return 2
    step_now = vals[-1][0]
    best = min(vals, key=lambda t: t[1])
    p(f"VAL rows: {len(vals)} | first {vals[0][0]} @{vals[0][1]:.4f} | latest {step_now} @{vals[-1][1]:.4f}")
    p(f"best: step {best[0]} @{best[1]:.4f} | remaining to {END_STEP} at log step {step_now}: {END_STEP - step_now} steps")
    if LOG_A2.exists():
        a2 = re.findall(r"VAL step (\d+) \| val_ce ([\d.]+)", LOG_A2.read_text(errors="replace"))
        if a2:
            a2b = min(float(v) for _, v in a2)
            p(f"A2 best (its own log): {a2b:.4f} | A3 best - A2 best = {best[1] - a2b:+.4f}")

    p("")
    p("recent VAL (last 15 rows):")
    for s, v in vals[-15:]:
        p(f"  step {s:5d}  val_ce {v:.4f}")
    p("")
    # slope over the last 30 VAL rows (3000 steps)
    k = min(30, len(vals))
    xs = [s for s, _ in vals[-k:]]
    ys = [v for _, v in vals[-k:]]
    b, a = ols(xs, ys)
    p(f"OLS slope over last {k} VAL rows ({xs[0]}..{xs[-1]}): {b:+.6f} CE/step = {b * 100:+.5f} CE/100 steps")
    if b < 0:
        proj = a + b * END_STEP
        gain = vals[-1][1] - proj
        p(f"projected val_ce at step {END_STEP} (linear, from this window): {proj:.4f}  ({-gain:+.4f} vs latest)")
        p(f"projected best at end if slope holds: {min(best[1], proj):.4f}")
    else:
        p("slope is flat or rising in this window -> no descent to project; end value ~ latest/mean")
    # second window: previous 30 rows, to see whether descent is slowing
    if len(vals) >= 60:
        xs2 = [s for s, _ in vals[-60:-30]]
        ys2 = [v for _, v in vals[-60:-30]]
        b2, _ = ols(xs2, ys2)
        p(f"previous window OLS ({xs2[0]}..{xs2[-1]}): {b2:+.6f} CE/step -> slope change {(b - b2) * 100:+.5f} CE/100 steps")
    p(f"median of last 10 VAL: {st.median(ys[-10:]):.4f} | min of last 10: {min(ys[-10:]):.4f}")

    p("")
    if XRAY.exists():
        rows = [json.loads(l) for l in XRAY.read_text().splitlines() if l.strip()]
        p(f"XRAY rows: {len(rows)} (steps {rows[0]['step']} .. {rows[-1]['step']})")
        for r in (rows[-3:] if len(rows) >= 3 else rows):
            layers = r.get("layers", {})
            ents = [layers[k2]["router_entropy"] for k2 in layers if layers[k2].get("router_entropy") is not None]
            memf = [layers[k2]["mem_frac"] for k2 in layers if layers[k2].get("mem_frac") is not None]
            used = [layers[k2]["active_experts"] for k2 in layers if layers[k2].get("active_experts") is not None]
            if ents:
                p(f"  step {r['step']:5d}  val {r.get('val', float('nan')):.4f}"
                  f"  router_entropy {st.mean(ents):.4f}  active_experts {st.mean(used):.2f}"
                  f"  mem_frac {st.mean(memf):.3f}")
    else:
        p("no xray.jsonl")

    OUT.write_text("\n".join(out) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
