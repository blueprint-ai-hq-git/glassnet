#!/usr/bin/env python3
"""twin_gap_analysis.py - 2026-12-28.

Read-only analysis of the finished PLAIN CONTROL TWIN verdict (TWIN-VERDICT.txt:
GLASS WORSE, twin 3.58075 vs glass 4.12109). Question it answers:

  Is the gap an endpoint artefact (twin still descending when it stopped,
  glass already past its peak), or is it a steady gap that was present
  throughout training?

Sources: lens/runs/twin_sft.log, lens/runs/clean_sft.log (VAL step lines only).
No training, no GPU. Output: lens/runs/TWIN-GAP-ANALYSIS.json + stdout.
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


def ols_slope(xs, ys):
    n = len(xs)
    if n < 2:
        return None
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / den if den else None


def quartile_stats(rows):
    n = len(rows)
    q = max(1, n // 4)
    out = []
    for i in range(4):
        chunk = rows[i * q:(i + 1) * q] if i < 3 else rows[3 * q:]
        d = [r["twin"] - r["glass"] for r in chunk]
        out.append({
            "quarter": i + 1,
            "steps": [chunk[0]["step"], chunk[-1]["step"]],
            "n": len(chunk),
            "mean_delta": round(sum(d) / len(d), 4),
            "min_delta": round(min(d), 4),
            "max_delta": round(max(d), 4),
        })
    return out


def main():
    glass = parse(os.path.join(ROOT, "lens/runs/clean_sft.log"))
    twin = parse(os.path.join(ROOT, "lens/runs/twin_sft.log"))
    steps = sorted(set(glass) & set(twin))
    rows = [{"step": s, "glass": glass[s], "twin": twin[s]} for s in steps]
    deltas = [r["twin"] - r["glass"] for r in rows]
    all_steps = sorted(twin)
    last_step = all_steps[-1]

    # tail = last 1500 steps of each arm
    tail_g = [(s, glass[s]) for s in sorted(glass) if s >= last_step - 1500]
    tail_t = [(s, twin[s]) for s in all_steps if s >= last_step - 1500]
    slope_g = ols_slope([s / 1000.0 for s, _ in tail_g], [v for _, v in tail_g])
    slope_t = ols_slope([s / 1000.0 for s, _ in tail_t], [v for _, v in tail_t])

    g_best_s = min(glass, key=glass.get)
    t_best_s = min(twin, key=twin.get)
    g_last = glass[max(glass)]
    t_last = twin[max(twin)]

    res = {
        "matched_points": len(rows),
        "step_range": [steps[0], steps[-1]] if steps else [],
        "twin_lower_at_all_matched": all(d < 0 for d in deltas),
        "delta_first": round(deltas[0], 4),
        "delta_last": round(deltas[-1], 4),
        "delta_mean": round(sum(deltas) / len(deltas), 4),
        "delta_min": round(min(deltas), 4),
        "delta_max": round(max(deltas), 4),
        "quartiles": quartile_stats(rows),
        "twin_best": {"step": t_best_s, "ce": round(twin[t_best_s], 5),
                      "is_final_step": t_best_s == max(twin)},
        "glass_best": {"step": g_best_s, "ce": round(glass[g_best_s], 5),
                       "is_final_step": g_best_s == max(glass)},
        "glass_regression_after_best": round(g_last - glass[g_best_s], 5),
        "twin_regression_after_best": round(t_last - twin[t_best_s], 5),
        "tail_last_1500_steps": {
            "slope_twin_ce_per_1000": round(slope_t, 5),
            "slope_glass_ce_per_1000": round(slope_g, 5),
            "n_twin": len(tail_t), "n_glass": len(tail_g),
        },
    }
    with open(os.path.join(ROOT, "lens/runs/TWIN-GAP-ANALYSIS.json"), "w") as fh:
        json.dump(res, fh, indent=1)

    print(f"matched val points {len(rows)} steps {res['step_range']}")
    print(f"twin lower at all matched: {res['twin_lower_at_all_matched']}")
    print(f"delta twin-glass: first {res['delta_first']:+.4f} last {res['delta_last']:+.4f} "
          f"mean {res['delta_mean']:+.4f} range [{res['delta_min']:+.4f}, {res['delta_max']:+.4f}]")
    for q in res["quartiles"]:
        print(f"  Q{q['quarter']} steps {q['steps']}: mean {q['mean_delta']:+.4f} "
              f"[{q['min_delta']:+.4f}, {q['max_delta']:+.4f}] n={q['n']}")
    print(f"twin best {res['twin_best']}  glass best {res['glass_best']}")
    print(f"regression after best: glass +{res['glass_regression_after_best']} "
          f"twin +{res['twin_regression_after_best']}")
    tl = res["tail_last_1500_steps"]
    print(f"tail last 1500 steps: twin slope {tl['slope_twin_ce_per_1000']:+.4f} CE/1000 steps (n={tl['n_twin']}), "
          f"glass slope {tl['slope_glass_ce_per_1000']:+.4f} CE/1000 steps (n={tl['n_glass']})")


if __name__ == "__main__":
    main()
