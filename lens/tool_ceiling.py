"""Ceiling check for tool use: if the model routed every problem to the calculator, how often would the calculator produce the answer?

WHY THIS BEFORE ANY RETRAINING
    The calculator is exact (1,949/1,949 in-scope corpus statements) and the training corpus was 22.7% arithmetically wrong. The
    obvious next move is a model that CALLS the calculator instead of imitating arithmetic. But before training anything, one question
    is answerable with no model at all:

        For the in-domain held-out questions, can the calculator even produce the reference answer?

    This finds every arithmetic expression in a question, evaluates it, and asks whether that value IS the reference answer. If the
    ceiling is low, a router cannot help and the bottleneck is problem understanding, not arithmetic. If the ceiling is high, the
    router is the whole game and it should be trained.

WHAT IT MEASURES, AND WHAT IT REFUSES TO GUESS
    * zero expressions in the question              -> "not reachable by arithmetic"
    * expressions present but none equals the answer -> "reachable in principle, needs a multi-step planner"
    * exactly one expression equals the answer       -> "reachable, single step"
    A question with two expressions where only one matches is counted as single-step reachable, and that is stated.

PREDICTION
    >= 40.00% of in-domain held-out references are reachable by a single expression from the question.
FALSIFIER
    < 15.00% means the calculator cannot answer this distribution at all and a router is the wrong investment.
"""

import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from lens.calc_tool import evaluate, expressions

CORPUS = os.path.join(ROOT, "data", "external", "meta-math__MetaMathQA", "MetaMathQA-395K.json")
N_Q = int(os.environ.get("CEIL_N", "300"))


def reference_of(row):
    """The final stated answer of a worked solution, if it states one plainly."""
    txt = str(row.get("response", ""))
    m = re.findall(r"(?i)the answer is[:\s]*\$?([\-0-9,\.]+)", txt)
    if not m:
        return None
    try:
        return int(m[-1].replace(",", "").split(".")[0])
    except Exception:
        return None


rows = json.load(open(CORPUS))[:150000]
groups = sorted({str(r.get("original_question", r.get("query", ""))).strip().lower() for r in rows})
val = set(groups[-len(groups) // 50:])
held = [r for r in rows if str(r.get("original_question", r.get("query", ""))).strip().lower() in val][:N_Q]

no_expr = 0
no_match = 0
single = 0
examples = []
for r in held:
    q = str(r.get("query", r.get("original_question", "")))
    ref = reference_of(r)
    exprs = expressions(q)
    vals = []
    for a, op, b, span in exprs:
        v, why = evaluate(a, op, b)
        if why is None:
            vals.append((span, v))
    if not exprs:
        no_expr += 1
    if ref is None:
        continue
    hits = [s for s, v in vals if v == ref]
    if hits:
        single += 1
        if len(examples) < 5:
            examples.append("%s -> %d   (question: %s)" % (hits[0], ref, q[:60]))
    else:
        no_match += 1

n = max(1, len(held))
print("in-domain held-out questions examined: %d" % len(held))
print("  no arithmetic expression in the question : %d (%.1f%%)" % (no_expr, 100.0 * no_expr / n))
print("  reference reachable in ONE step          : %d (%.2f%%)" % (single, 100.0 * single / n))
print("  reference not reachable from any single expression: %d (%.2f%%)" % (no_match, 100.0 * no_match / n))
for e in examples:
    print("   %s" % e)
acc = 100.0 * single / n
print("\nFINAL  single-step reachability: %.2f%%   [prediction >= 40.00%%, falsifier < 15.00%%]" % acc)
print("FINAL  verdict: %s" % ("PREDICTION MET" if acc >= 40.0 else ("FALSIFIER FIRED" if acc < 15.0 else "IN BETWEEN, NO VERDICT")))
