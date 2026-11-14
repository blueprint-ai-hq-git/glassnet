#!/usr/bin/env python3
"""Print ONLY the last complete run's rows from a *_history.jsonl file.

WHY THIS EXISTS (found 2026-11-14 08:45 by measurement, not by reading): the trainer APPENDS to
<out>_history.jsonl. When an arm is re-run into the same --out, the file holds both runs. d512_e9_s2 was killed at
21:39 after 6 epochs and re-run at 08:29, so its history had 12 rows with epochs [1,2,3,4,5,6,1,2,3,4,5,6]. Any tool
that reads the whole file - including tools/compare_arms.py, which this feeds - would then report a 'curve' made of two
different runs: a wrong number with a plausible shape. The file is not touched; the last run is selected by splitting
wherever the epoch counter resets to 1.

Usage: python3 tools/tail_run.py <history.jsonl>   -> prints the last run's rows as JSONL on stdout
"""
import json
import sys

path = sys.argv[1]
rows = [json.loads(l) for l in open(path) if l.strip()]
runs, cur = [], []
for r in rows:
    if r.get("epoch") == 1 and cur:
        runs.append(cur)
        cur = []
    cur.append(r)
if cur:
    runs.append(cur)
if not runs:
    sys.exit("no rows in %s" % path)
for r in runs[-1]:
    print(json.dumps(r))
sys.stderr.write("%s: %d runs found, emitted the last one (%d epochs)\n"
                 % (path.split("/")[-1], len(runs), len(runs[-1])))
