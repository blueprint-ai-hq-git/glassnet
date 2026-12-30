#!/usr/bin/env python3
"""Compare the held-out chat-CE validation trajectory of the three wide (1..20)
answer-coverage seeds (anscov2 / anscov2_s2 / anscov2_s3) at MATCHING steps.

Read-only on the trainer logs. Writes lens/runs/ANSCOV2-SEED-TRAJECTORY.json
and prints a small table: at each step where all seeds that have run it
reported a VAL line, chat CE per seed + spread (max-min).

Why: a seed that "finishes" is not evidence it replicated; matching-step CE
shows whether seed 3 follows the same curve as seeds 1-2 or is an outlier
before its gate is scored.
"""
import json
import os
import re
import sys

RUNS = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "runs"))
LOGS = {
    1: os.path.join(RUNS, "anscov2_sft.log"),
    2: os.path.join(RUNS, "anscov2_s2_sft.log"),
    3: os.path.join(RUNS, "anscov2_s3_sft.log"),
}
VAL_RE = re.compile(
    r"\[pool-sft\] VAL step (\d+) \| chat CE ([0-9.]+) \| best ([0-9.]+)"
)


def read_seed(path):
    """step -> (chat_ce, best) from the trainer log's VAL lines."""
    out = {}
    if not os.path.exists(path):
        return out
    with open(path, "r", errors="replace") as fh:
        for line in fh:
            m = VAL_RE.search(line)
            if m:
                step = int(m.group(1))
                out[step] = (float(m.group(2)), float(m.group(3)))
    return out


def main():
    seeds = {s: read_seed(p) for s, p in LOGS.items()}
    counts = {s: len(v) for s, v in seeds.items()}
    common_all = sorted(set.intersection(*(set(v) for v in seeds.values())))
    rows = []
    for step in common_all:
        ces = [seeds[s][step][0] for s in (1, 2, 3)]
        rows.append({
            "step": step,
            "ce": {str(s): seeds[s][step][0] for s in (1, 2, 3)},
            "spread": round(max(ces) - min(ces), 4),
        })
    # newest VAL step reached per seed and its CE
    latest = {}
    for s, d in seeds.items():
        if d:
            st = max(d)
            latest[str(s)] = {"step": st, "chat_ce": d[st][0], "best": d[st][1]}
    # per-seed minimum CE seen so far and where
    minimum = {}
    for s, d in seeds.items():
        if d:
            st = min(d, key=lambda k: d[k][0])
            minimum[str(s)] = {"step": st, "chat_ce": d[st][0]}
    spreads = [r["spread"] for r in rows]
    summary = {
        "val_lines_per_seed": {str(s): c for s, c in counts.items()},
        "matching_steps_all_three": len(rows),
        "spread_mean": round(sum(spreads) / len(spreads), 4) if spreads else None,
        "spread_max": round(max(spreads), 4) if spreads else None,
        "spread_at_last_common_step": rows[-1] if rows else None,
        "latest_val_per_seed": latest,
        "lowest_val_ce_per_seed": minimum,
    }
    doc = {"source_logs": {str(s): os.path.relpath(p, os.path.dirname(RUNS)) for s, p in LOGS.items()},
           "summary": summary, "rows": rows}
    out_path = os.path.join(RUNS, "ANSCOV2-SEED-TRAJECTORY.json")
    with open(out_path, "w") as fh:
        json.dump(doc, fh, indent=2)

    print("VAL lines:", counts)
    print("matching VAL steps across all 3 seeds:", len(rows))
    if rows:
        print("step        seed1     seed2     seed3     spread")
        for r in rows[-10:]:
            print("%-10d  %-8.4f  %-8.4f  %-8.4f  %.4f"
                  % (r["step"], r["ce"]["1"], r["ce"]["2"], r["ce"]["3"], r["spread"]))
        print("mean spread over matching steps: %.4f | max: %.4f"
              % (summary["spread_mean"], summary["spread_max"]))
    print("latest VAL per seed:", json.dumps(latest))
    print("lowest VAL CE per seed:", json.dumps(minimum))
    print("wrote", out_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
