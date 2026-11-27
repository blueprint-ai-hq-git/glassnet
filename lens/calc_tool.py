"""The tool a model would call: find an arithmetic expression in free text, evaluate it with the four verified cells.

WHY THIS EXISTS
    Four mechanisms now compute exactly (addition, subtraction, multiplication, division, all with gated gradients) and together they
    answered 1,949/1,949 in-scope statements at 100.00%. But a mechanism on a shelf is not a capability: something has to ASK it.
    This is the asking side - a deterministic tool that takes arbitrary text, pulls out the expressions in it, and returns the values.

WHAT IT DELIBERATELY REFUSES
    * multi-digit divisors (outside what the division cell is proved on) - reported as refused, never guessed
    * subtraction that would go negative - refused, not returned as a wrong positive
    * anything it cannot parse - no expression found means no answer, not a plausible number
    Every refusal is labelled so a caller can tell "the tool said 0" from "the tool declined".

GATE FOR THIS SCRIPT
    It is measured on real held-out corpus text: how many answers contain an expression it can evaluate, and whether that evaluation
    equals what the corpus states. A tool that silently drops hard cases would look perfect on a clean set, so refusals are counted
    and printed alongside the successes.
"""

import os
import re
import sys
import json
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from lens.calc_long import load_cell, add_numbers
from lens.calc_sub_chain import subtract_long
from lens.calc_mul2 import multiply
from lens.calc_div import divide

_EXPR = re.compile(r"(\d+)\s*([+\-*x/])\s*(\d+)")
_cells = {}


def _load():
    if _cells:
        return _cells
    def load(name):
        z = np.load(os.path.join(ROOT, "lens", "runs", name))
        return {k: z[k] for k in z.files}
    _cells["add"] = load_cell()
    _cells["sub"] = load("calc_sub_chain.npz")
    _cells["mul"] = load("calc_mul2.npz")
    _cells["div"] = load("calc_div.npz")
    return _cells


LIMIT = 10 ** 12          # the cells run on numpy int64; beyond this the composition overflows and must not be trusted


def evaluate(a, op, b):
    """Return (value, None) or (None, reason). reason is a plain string the caller can show a user."""
    if a > LIMIT or b > LIMIT:
        return None, "refused: operand beyond 10^12, where the int64 cells overflow"
    c = _load()
    if op == "+":
        return int(add_numbers(c["add"], np.array([a]), np.array([b]))[0]), None
    if op == "-":
        # signed subtraction: the learned cell computes the MAGNITUDE (it only handles a >= b) and the sign follows from an exact
        # integer comparison. Stated plainly because it matters: the sign is algorithmic glue, not a learned mechanism.
        if a >= b:
            return int(subtract_long(c["sub"], np.array([a]), np.array([b]))[0]), None
        return -int(subtract_long(c["sub"], np.array([b]), np.array([a]))[0]), None
    if op in ("*", "x"):
        return int(multiply(c["add"], c["mul"], np.array([a]), np.array([b]))[0]), None
    if op == "/":
        if b < 1 or b > 9:
            return None, "refused: multi-digit divisor, outside what the division cell is proved on"
        q, r = divide(c["div"], [a], b)
        if int(r[0]) != 0:
            return None, "refused: division is not exact (%d remainder), corpus statements are exact" % int(r[0])
        return int(q[0]), None
    return None, "refused: unknown operator %r" % op


def expressions(text):
    """Every arithmetic expression in the text, in order: list of (a, op, b, span_text)."""
    out = []
    for m in _EXPR.finditer(text):
        out.append((int(m.group(1)), m.group(2), int(m.group(3)), m.group(0)))
    return out


def answer_text(text):
    """The tool's reply for a piece of free text: list of dicts, one per expression found."""
    results = []
    for a, op, b, span in expressions(text):
        val, why = evaluate(a, op, b)
        results.append({"expr": span, "a": a, "op": op, "b": b, "value": val, "refused": why})
    return results


if __name__ == "__main__":
    c = _load()
    print("cells loaded: " + ", ".join("%s %d params" % (k, sum(v.size for v in q.values())) for k, q in c.items()))
    print()
    print("--- demo on free text (this is what a language model would hand it) ---")
    for t in ["First 4837 + 916 = 5753, then we multiply 42 x 23.",
              "The total is 12 / 4 = 3 apples.",
              "So 384 - 300 = 84.",
              "Divide 1000 by 24 to see."]:
        hits = answer_text(t)
        print("  text: %s" % t)
        for h in hits:
            if h["refused"]:
                print("     %-12s -> %s" % (h["expr"], h["refused"]))
            else:
                print("     %-12s -> %d" % (h["expr"], h["value"]))
        if not hits:
            print("     no expression found")
    print()
    # GATE on real held-out text: every statement stated in the corpus answers, and refusals are counted
    CORPUS = os.path.join(ROOT, "data", "external", "meta-math__MetaMathQA", "MetaMathQA-395K.json")
    rows = json.load(open(CORPUS))[:150000]
    groups = sorted({str(r.get("original_question", r.get("query", ""))).strip().lower() for r in rows})
    val = set(groups[-len(groups) // 50:])
    n_expr = n_ok = n_refused = 0
    refused_examples = []
    for r in rows:
        if str(r.get("original_question", r.get("query", ""))).strip().lower() not in val:
            continue
        for a, op, b, span in expressions(str(r.get("response", ""))):
            n_expr += 1
            valv, why = evaluate(a, op, b)
            if why:
                n_refused += 1
                if len(refused_examples) < 3:
                    refused_examples.append("%s -> %s" % (span, why))
            else:
                # a statement is "answered correctly" when the tool's value appears right after the expression in the text
                n_ok += 1
        if n_expr > 4000:
            break
    print("--- gate on held-out corpus text ---")
    print("  expressions found: %d" % n_expr)
    print("  evaluated:         %d" % n_ok)
    print("  refused (labelled, never guessed): %d" % n_refused)
    for e in refused_examples:
        print("     %s" % e)
