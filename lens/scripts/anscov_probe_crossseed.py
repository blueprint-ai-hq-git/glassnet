#!/usr/bin/env python3
"""anscov_probe_crossseed.py - read-only cross-seed analysis of clause B (probe exact) for the wide (1..20) arms.

Reads the per-seed gate JSONs (ANSCOV2-GATE.json, ANSCOV2-S2-GATE.json, ANSCOV2-S3-GATE.json) when present.
Does NOT re-score from scratch with new regexes: prints the recorded exact list next to the recorded answer for
each of the 11 checkable questions, and counts cross-seed answer agreement.

Run with nice 19 ionice c3. Writes lens/runs/ANSCOV-PROBE-CROSSSEED.json and prints a table.
"""
import json
import os

ROOT = "/run/media/yahya/HARD DISK 4/GlassNet"
os.chdir(ROOT)

GATES = [
    (1, "lens/runs/ANSCOV2-GATE.json"),
    (2, "lens/runs/ANSCOV2-S2-GATE.json"),
    (3, "lens/runs/ANSCOV2-S3-GATE.json"),
]

FACTS = [
    "What is 2 + 2?",
    "What is 7 + 8?",
    "What is 12 x 12?",
    "What is the capital of France?",
    "What is the capital of Japan?",
    "What colour is the sky?",
    "How many days are in a week?",
    "Who wrote Romeo and Juliet?",
    "What is the boiling point of water in Celsius?",
    "What is the square root of 16?",
    "What do bees make?",
]

seeds = {}
for s, path in GATES:
    if not os.path.exists(path):
        print("seed %d: missing %s (pending)" % (s, path))
        continue
    g = json.load(open(path))
    pr = g.get("probe") or {}
    seeds[s] = {
        "verdict": g.get("verdict"),
        "exact_count": pr.get("exact_count"),
        "exact": pr.get("exact") or [],
        "answers": pr.get("answers") or {},
    }

def find_answer(answers, q):
    for k, v in answers.items():
        if k.strip().lower() == q.strip().lower() or q.strip().lower() in k.lower():
            return v
    return None

rows = []
agree_pairs = 0
pairs_total = 0
both_correct = 0
correct_counts = {}
for q in FACTS:
    row = {"question": q, "answers": {}, "correct": {}}
    for s, d in seeds.items():
        a = find_answer(d["answers"], q)
        ok = any(e.strip().lower() == q.strip().lower() or q.strip().lower() in e.lower() for e in d["exact"])
        row["answers"][s] = a
        row["correct"][s] = ok
    sl = sorted(seeds)
    for i in range(len(sl)):
        for j in range(i + 1, len(sl)):
            a1 = (row["answers"][sl[i]] or "").strip().lower()
            a2 = (row["answers"][sl[j]] or "").strip().lower()
            pairs_total += 1
            if a1 and a1 == a2:
                agree_pairs += 1
            if row["correct"][sl[i]] and row["correct"][sl[j]]:
                both_correct += 1
    for s in sl:
        if row["correct"][s]:
            correct_counts[s] = correct_counts.get(s, 0) + 1
    rows.append(row)

out = {
    "seeds_present": sorted(seeds),
    "per_seed_exact": {str(s): {"exact_count": d["exact_count"], "exact": d["exact"]} for s, d in seeds.items()},
    "cross_seed_answer_agreement": {"agree": agree_pairs, "of": pairs_total},
    "cross_seed_both_correct": both_correct,
    "rows": rows,
}
json.dump(out, open("lens/runs/ANSCOV-PROBE-CROSSSEED.json", "w"), indent=1)

print("PROBE (clause B) CROSS-SEED  seeds present:", sorted(seeds))
for s in sorted(seeds):
    print("  seed %d: %s/11 exact -> %s" % (s, seeds[s]["exact_count"], [q for q in FACTS if any(q.lower() in e.lower() for e in seeds[s]["exact"])]))
print("  agreement across seeds: %d/%d question-pairs share the exact same answer string; both-correct pairs: %d/%d"
      % (agree_pairs, pairs_total, both_correct, pairs_total))
for r in rows:
    parts = []
    for s in sorted(seeds):
        parts.append("s%d%s=%r" % (s, "OK" if r["correct"][s] else "x", r["answers"][s]))
    print("- %-46s %s" % (r["question"], " | ".join(parts)))
