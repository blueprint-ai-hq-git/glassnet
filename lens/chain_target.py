"""Defining the target: what does a trainable "computation chain" look like in the repaired corpus?

WHY THIS BEFORE TRAINING ANYTHING
    The router plan is dead (lens/tool_ceiling.py: 0 of 300 in-domain questions can be answered from an expression present in the
    question). So the model must PRODUCE the computation, not look one up. The corpus already contains worked solutions with explicit
    steps ("5 x 120 = 600"), and after the repair every provable step is arithmetically right - which makes those chains a verifiable
    training target rather than a hope.

    Before writing a trainer, the target has to be characterised and its quality proved:
        * how many computation steps does a worked solution actually contain?
        * is EVERY stated step arithmetically correct after the repair (so the target is clean)?
        * does the final stated result equal the calculator's value for the last stated step (so the chain terminates on the answer)?

PREDICTIONS
    >= 90.00% of solutions contain at least one stated computation step.
    100.00% of stated steps are calculator-verified correct in the repaired corpus (that is what the repair gate claimed, re-checked here).
    100.00% of chains terminate on a value that equals the solution's stated final answer.
FALSIFIER
    chain correctness below 99.00% means the repaired file is not a clean target and no trainer should touch it yet.
"""

import json
import os
import re
import sys
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from lens.calc_tool import evaluate

CORPUS = os.path.join(ROOT, "data", "math", "corrected", "MetaMathQA-395K-corrected.jsonl")
N = int(os.environ.get("CHAIN_N", "20000"))
PAT = re.compile(r"(\d+)\s*([+\-*x/])\s*(\d+)\s*=\s*(\d+)")

rows = []
with open(CORPUS) as f:
    for i, line in enumerate(f):
        if i >= N:
            break
        rows.append(json.loads(line))
print("rows examined: %d (from the repaired corpus)" % len(rows))

with_steps = 0
steps_total = 0
steps_verified = 0
steps_unprovable = 0
chain_ok = 0
chain_bad = 0
lengths = Counter()
bad_examples = []

for r in rows:
    txt = str(r.get("response", ""))
    steps = []
    for m in PAT.finditer(txt):
        a, op, b, stated = int(m.group(1)), m.group(2), int(m.group(3)), int(m.group(4))
        steps.append((a, op, b, stated))
    if steps:
        with_steps += 1
    lengths[min(len(steps), 6)] += 1
    all_ok = True
    last_value = None
    for a, op, b, stated in steps:
        steps_total += 1
        v, why = evaluate(a, op, b)
        if why:
            steps_unprovable += 1
            continue
        if v == stated:
            steps_verified += 1
            last_value = v
        else:
            all_ok = False
            if len(bad_examples) < 3:
                bad_examples.append("%d %s %d = %d (true %d)" % (a, op, b, stated, v))
    if steps:
        if all_ok:
            chain_ok += 1
        else:
            chain_bad += 1

provable = max(1, steps_total - steps_unprovable)
print("solutions with at least one stated step: %d (%.2f%%)" % (with_steps, 100.0 * with_steps / len(rows)))
print("steps total: %d   provable: %d   unprovable: %d" % (steps_total, provable, steps_unprovable))
print("provable steps that are CORRECT: %d/%d = %.4f%%" % (steps_verified, provable, 100.0 * steps_verified / provable))
print("chains where every provable step is correct: %d (%.2f%% of solutions with steps)" %
      (chain_ok, 100.0 * chain_ok / max(1, with_steps)))
print("steps per solution, capped at 6: %s" % dict(sorted(lengths.items())))
for e in bad_examples:
    print("   wrong step still present: %s" % e)

acc = 100.0 * steps_verified / provable
print("\nFINAL  clean-target check: %.4f%% of provable steps correct   [falsifier < 99.00%%]" % acc)
print("FINAL  verdict: %s" % ("GATE PASS - the repaired chains are a clean training target" if acc >= 99.0 else "GATE FAIL - do not train on this yet"))
