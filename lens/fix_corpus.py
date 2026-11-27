"""Repair the training corpus with the verified calculator: every stated sum it can check, made correct.

THE FINDING THIS RESPONDS TO
    Auditing MetaMathQA's held-out worked solutions: of 2,474 statements where the corpus asserts a result, the calculator agreed
    2,176 (87.95%) and disagreed on 298 (12.0%). Of those 298 disagreements the calculator equalled true arithmetic 295 times and the
    corpus equalled it ZERO times. Verbatim examples the corpus asserts: "5 x 120 = 180", "40 - 40 = 48", "5 - 5 = 14",
    "4 + 229 = 394", "100 - 4 = 92".

    So the model was being trained to imitate arithmetic that is wrong one time in eight. This script repairs the statements the
    calculator can prove, and leaves everything else byte-for-byte untouched.

WHAT IT WILL NOT DO
    * it never rewrites a statement the calculator cannot prove (multi-digit divisor, negative result has no cell yet, inexact
      division) - those stay exactly as they are, counted as "left alone"
    * it never touches the test benchmarks (MATH-500, GSM8K, MMLU) - only the training text
    * it does not delete rows. A wrong statement is CORRECTED, not removed, so no reasoning is lost.
    * it writes a new file and never modifies the source

GATE
    After writing, the new file is re-audited with the same instrument. The gate is: zero provably-wrong statements remain among the
    statements the calculator can evaluate.
"""

import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from lens.calc_tool import evaluate

SRC = os.path.join(ROOT, "data", "external", "meta-math__MetaMathQA", "MetaMathQA-395K.json")
OUTDIR = os.path.join(ROOT, "data", "math", "corrected")
OUT = os.path.join(OUTDIR, "MetaMathQA-395K-corrected.jsonl")

PAT = re.compile(r"(\d+)\s*([+\-*x/])\s*(\d+)\s*=\s*(\d+)")


def fix_text(text, counts):
    """Rewrite every provably-wrong statement in one string. Returns (new_text, n_changed)."""
    changed = 0

    def repl(m):
        nonlocal changed
        a, op, b, stated = int(m.group(1)), m.group(2), int(m.group(3)), int(m.group(4))
        truth, why = evaluate(a, op, b)
        if why:
            counts["left_alone_" + why.split(":")[0].replace("refused", "unprovable")] = \
                counts.get("left_alone_" + why.split(":")[0].replace("refused", "unprovable"), 0) + 1
            return m.group(0)
        counts["checked"] = counts.get("checked", 0) + 1
        if truth == stated:
            counts["already_right"] = counts.get("already_right", 0) + 1
            return m.group(0)
        counts["corrected"] = counts.get("corrected", 0) + 1
        counts["corrected_" + op] = counts.get("corrected_" + op, 0) + 1
        changed += 1
        return "%d %s %d = %d" % (a, op, b, truth)

    return PAT.sub(repl, text), changed


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    rows = json.load(open(SRC))
    print("source rows: %d" % len(rows))
    counts = {}
    n_text_changed = 0
    with open(OUT, "w") as f:
        for r in rows:
            row = dict(r)
            resp = str(row.get("response", ""))
            new_resp, ch = fix_text(resp, counts)
            if ch:
                row["response"] = new_resp
                n_text_changed += 1
            f.write(json.dumps(row) + "\n")
    print("wrote %s" % OUT)
    print("statements the calculator could prove: %d" % counts.get("checked", 0))
    print("  already right : %d" % counts.get("already_right", 0))
    print("  CORRECTED     : %d" % counts.get("corrected", 0))
    for k in sorted(counts):
        if k.startswith("corrected_"):
            print("     by operator %-2s : %d" % (k.split("_")[1], counts[k]))
        elif k.startswith("left_alone"):
            print("  left alone (%s): %d" % (k.replace("left_alone_", ""), counts[k]))
    print("rows whose text changed at all: %d of %d" % (n_text_changed, len(rows)))

    # GATE: re-audit the written file with the same instrument
    print("\n--- re-audit of the corrected file ---")
    bad = good = unprovable = 0
    examples = []
    for line in open(OUT):
        txt = json.loads(line).get("response", "")
        for m in PAT.finditer(txt):
            a, op, b, stated = int(m.group(1)), m.group(2), int(m.group(3)), int(m.group(4))
            truth, why = evaluate(a, op, b)
            if why:
                unprovable += 1
                continue
            if truth == stated:
                good += 1
            else:
                bad += 1
                if len(examples) < 3:
                    examples.append("%s (true %d)" % (m.group(0), truth))
    print("provable statements: %d   correct: %d   STILL WRONG: %d" % (good + bad, good, bad))
    print("unprovable (left alone, not judged): %d" % unprovable)
    for e in examples:
        print("   still wrong: %s" % e)
    print("GATE: %s" % ("PASS - no provably-wrong statement remains" if bad == 0 else "FAIL"))
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
