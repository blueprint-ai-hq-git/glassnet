#!/usr/bin/env python3
"""Pre-flight check for the SCRATCH arm's chained eval step (run_scratch.sh).
Read-only, CPU-only. Verifies the chained eval inputs exist before training ends,
and that the scratch pool really contains the scratchpad rows the arm claims."""
import json
import os
import sys

ROOT = "/run/media/yahya/HARD DISK 4/GlassNet"
FILES = [
    "part2/eval_scratch.py",
    "probe_chat.py",
    "eval_speech.py",
    "part2/data/poolSCRATCH.jsonl",
    "data/valBIG/val.jsonl",
    "lens/runs/roll-DIST2-100M/final.pt",
]


def main():
    ok = True
    for rel in FILES:
        p = os.path.join(ROOT, rel)
        if os.path.exists(p):
            print(f"OK   {rel} {os.path.getsize(p)} bytes")
        else:
            ok = False
            print(f"MISS {rel}")
    pool = os.path.join(ROOT, "part2/data/poolSCRATCH.jsonl")
    if os.path.exists(pool):
        n = 0
        with_scratch = 0
        tracks = {}
        for line in open(pool, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            n += 1
            d = json.loads(line)
            t = d.get("track") or d.get("src") or d.get("source") or "?"
            tracks[t] = tracks.get(t, 0) + 1
            if "scratch" in line.lower():
                with_scratch += 1
        print(f"POOL rows={n} with_'scratch'={with_scratch} tracks={dict(sorted(tracks.items(), key=lambda kv: -kv[1])[:8])}")
        print(f"POOL keys_of_row0={sorted(json.loads(next(open(pool, encoding='utf-8'))).keys())}")
    print("PREFLIGHT", "PASS" if ok else "FAIL", "missing_files", 0 if ok else sum(1 for r in FILES if not os.path.exists(os.path.join(ROOT, r))))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
