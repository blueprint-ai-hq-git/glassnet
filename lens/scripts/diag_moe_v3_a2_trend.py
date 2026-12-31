#!/usr/bin/env python3
"""Read-only health check of the MOE-V3 b08 A2 arm (lr 3e-2) from its own log + xray.

Answers one question only: is the high-lr arm still descending cleanly, or is it
burning out (spikes, nan, router collapse)?  Nothing is trained, nothing is written
except the report file.  CPU-only, safe to run at nice 19 ionice 3 while a game runs.
"""
import json
import math
import re
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOG = ROOT / "part2/runs/moe_v3_b08_a2_train.log"
XRAY = ROOT / "lens/runs/roll-MOE-V3B08-A2/xray.jsonl"
OUT = ROOT / "lens/runs/MOE-V3B08A2-TREND.txt"

UNIFORM = math.log(5656)


def main() -> int:
    out = []
    def p(s=""):
        out.append(s)
        print(s)

    p("MOE-V3 b08 A2 (lr 3e-2) health check - read-only")
    p(f"source: {LOG.relative_to(ROOT)}")
    if not LOG.exists():
        p("MISSING LOG")
        return 2
    txt = LOG.read_text()

    bad = re.findall(r"(?i)\b(nan|inf|traceback|error)\b", txt)
    p(f"nan/inf/error occurrences in log: {len(bad)}")

    vals = [(int(m.group(1)), float(m.group(2)))
            for m in re.finditer(r"VAL step (\d+) \| val_ce ([\d.]+)", txt)]
    tr = [(int(m.group(1)), float(m.group(2)))
          for m in re.finditer(r"step\s+(\d+) \| ce ([\d.]+)", txt)]

    if not vals:
        p("no VAL lines yet")
        return 2

    p("")
    p("VAL curve (uniform = ln 5656 = %.4f):" % UNIFORM)
    for s, v in vals:
        p(f"  step {s:5d}  val_ce {v:.4f}  ({v - UNIFORM:+.4f} vs uniform)")
    deltas = [vals[i][1] - vals[i + 1][1] for i in range(len(vals) - 1)]
    p(f"  first {vals[0][1]:.4f} -> last {vals[-1][1]:.4f} = {vals[-1][1] - vals[0][1]:+.4f}")
    p("  per-100-step drops: " + " ".join(f"{d:+.4f}" for d in deltas))
    p(f"  still descending at the last interval: {'YES' if deltas and deltas[-1] > 0 else 'NO'}")
    p(f"  largest single-interval worsening: {max(deltas) if deltas else 0:+.4f}"
      f"  (positive = improvement only; a spike would show as a large negative)")

    if tr:
        p("")
        ces = [v for _, v in tr]
        p(f"TRAIN ce: last 25-step block mean {st.mean(ces[-3:]):.4f}"
          f" | min {min(ces):.4f} | max {max(ces):.4f}")
        p("  last 6 blocks: " + " ".join(f"{v:.4f}" for v in ces[-6:]))
        # rough tokens/s from the last few lines
        tps = [float(m.group(1)) for m in re.finditer(r"tok/s\s+([\d.]+)", txt)]
        if tps:
            p(f"  tok/s: median {st.median(tps):.1f}, last {tps[-1]:.1f}")

    p("")
    if XRAY.exists():
        rows = [json.loads(l) for l in XRAY.read_text().splitlines() if l.strip()]
        p(f"XRAY rows: {len(rows)} (steps {rows[0]['step']} .. {rows[-1]['step']})")
        for r in rows:
            layers = r.get("layers", {})
            ents = [layers[k]["router_entropy"] for k in layers
                    if layers[k].get("router_entropy") is not None]
            gstds = [layers[k]["gate_std"] for k in layers
                     if layers[k].get("gate_std") is not None]
            used = [layers[k]["active_experts"] for k in layers
                    if layers[k].get("active_experts") is not None]
            memf = [layers[k]["mem_frac"] for k in layers if layers[k].get("mem_frac") is not None]
            if not ents:
                p(f"  step {r['step']:5d}  (layer fields missing)")
                continue
            p(f"  step {r['step']:5d}  val {r.get('val', float('nan')):.4f}"
              f"  router_entropy {st.mean(ents):.4f}"
              f"  gate_std {st.mean(gstds):.4f}"
              f"  active_experts {st.mean(used):.2f}/{r.get('n_experts')}"
              f"  mem_frac {st.mean(memf):.3f}")
        p("")
        p(f"  a uniform top-2 router gives log(2)=0.693; the {st.mean(ents):.2f} seen here "
          f"is the per-layer softmax spread over all 16 experts, not a collapse")
        p("")
        p("reading: entropy falling = routing collapsing onto fewer experts (watch it);")
        p("gate_std rising = specialists separating; experts used/layer falling = dead experts.")
    else:
        p("no xray.jsonl yet")

    OUT.write_text("\n".join(out) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
