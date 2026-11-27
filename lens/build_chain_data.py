"""Build the expression-formation training set from the repaired corpus, and check it actually terminates on the answer.

WHY
    The router plan is dead (0 of 300 in-domain questions are answerable from an expression already present in the question), so the
    model has to PRODUCE the computation. The repaired corpus gives a verifiable target: worked solutions whose stated steps the
    calculator confirms (99.94% of provable steps correct after the second repair).

    Before any trainer touches this, two things must be true and are checked here:
        1. a chain exists for enough solutions to train on
        2. the chain TERMINATES on the solution's own final answer - otherwise training on steps teaches arithmetic that does not
           lead to the answer being marked correct

WHAT IS WRITTEN
    data/math/chains/chains.jsonl, one record per solution: question, the verified steps, the final answer, and whether the last
    verified step's value equals that answer. Only solutions with at least one calculator-verified step are written.

PREDICTIONS
    >= 35.00% of solutions yield a usable chain (the earlier count on 20,000 rows was 41.49% with any step).
    >= 85.00% of those chains terminate on the stated final answer.
FALSIFIER
    terminus below 70.00% means chains do not lead to the graded answer and a chain-trained model would optimise the wrong thing.
"""

import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from lens.calc_tool import evaluate
from lens.expr_norm import normalise

SRC = os.path.join(ROOT, "data", "math", "corrected", "MetaMathQA-395K-corrected.jsonl")
OUTDIR = os.path.join(ROOT, "data", "math", "chains")
OUT = os.path.join(OUTDIR, "chains.jsonl")
PAT = re.compile(r"(\d+)\s*([+\-*x/])\s*(\d+)\s*=\s*(\d+)")


def final_answer(txt):
    m = re.findall(r"(?i)the answer is[:\s]*\$?([\-]?[0-9][0-9,\.]*)", txt)
    if not m:
        return None
    s = m[-1].replace(",", "").rstrip(".")
    try:
        return int(float(s))
    except Exception:
        return None


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    n = kept = term_ok = 0
    written = 0
    with open(OUT, "w") as out:
        for line in open(SRC):
            n += 1
            row = json.loads(line)
            resp, _norm_counts = normalise(str(row.get("response", "")))
            q = str(row.get("query", row.get("original_question", "")))
            steps = []
            for m in PAT.finditer(resp):
                a, op, b, stated = int(m.group(1)), m.group(2), int(m.group(3)), int(m.group(4))
                v, why = evaluate(a, op, b)
                if why is None and v == stated:
                    steps.append({"a": a, "op": op, "b": b, "result": v})
            if not steps:
                continue
            kept += 1
            ans = final_answer(resp)
            terminates = (ans is not None and steps[-1]["result"] == ans)
            if terminates:
                term_ok += 1
            out.write(json.dumps({"question": q, "steps": steps, "answer": ans,
                                  "terminates": terminates}) + "\n")
            written += 1
    pct_keep = 100.0 * kept / max(1, n)
    pct_term = 100.0 * term_ok / max(1, kept)
    print("solutions read: %d" % n)
    print("solutions with at least one VERIFIED step: %d (%.2f%%)" % (kept, pct_keep))
    print("  of those, chain terminates on the stated final answer: %d (%.2f%%)" % (term_ok, pct_term))
    print("written: %s  (%d records, %.1f MB)" % (OUT, written, os.path.getsize(OUT) / 1e6))
    print("\nFINAL  usable-chain coverage %.2f%%   [prediction >= 35.00%%]" % pct_keep)
    print("FINAL  termini accuracy    %.2f%%   [prediction >= 85.00%%, falsifier < 70.00%%]" % pct_term)
    ok = pct_keep >= 35.0 and pct_term >= 85.0
    print("FINAL  verdict: %s" % ("GATE PASS - usable chain target, terminates on the graded answer" if ok
                                  else ("FALSIFIER FIRED" if pct_term < 70.0 else "IN BETWEEN, NO VERDICT")))


if __name__ == "__main__":
    main()
