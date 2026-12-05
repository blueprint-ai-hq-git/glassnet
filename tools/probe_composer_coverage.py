"""IS A COMPOSER EVEN VIABLE? Upper bound, measured before building anything.

The maths line has failed six times to make a 15M next-token model solve problems, while the parts this project proved are exact:
single-operation arithmetic 100% on 300 unseen, four-digit addition 100%, composition 69.7-74.6%.

A composer would read a question, turn it into operations, run the exact arithmetic, and answer. Before building one, the ceiling of
that idea is measurable: for each held-out question, can the reference answer be REACHED by arithmetic on numbers that literally
appear in the question? If the operation is stated in the text (1-3 numbers with an operator, or a short sequence), a parser has
something to work with. If the answer needs quantities that appear only in the solution, or a step the question does not state, no
parser can get there from the question alone.

This does not test a parser - it tests whether a parser COULD succeed, which is the question that decides whether to build one.
"""
import json
import re
import sys
from itertools import product

P = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
rows = json.load(open(P + "/data/external/meta-math__MetaMathQA/MetaMathQA-395K.json"))[:150000]
groups = sorted({str(r.get("original_question", r.get("query", ""))).strip().lower() for r in rows})
val_groups = set(groups[-len(groups) // 50:])
held = [r for r in rows if str(r.get("original_question", r.get("query", ""))).strip().lower() in val_groups][:300]
print("held-out questions: %d" % len(held))


def nums(t):
    out = []
    for m in re.finditer(r"\d+(?:\.\d+)?", t):
        try:
            out.append(float(m.group(0)))
        except Exception:
            pass
    return out


def ref_answer(r):
    a = re.split("the answer is:", str(r.get("response", "")), flags=re.I)[-1].strip()
    m = re.search(r"-?\d+(?:\.\d+)?", a)
    return float(m.group(0)) if m else None


reach1 = reach2 = reach3 = 0
expressions_in_text = 0
for r in held:
    q = str(r.get("query", ""))
    want = ref_answer(r)
    if want is None:
        continue
    vs = nums(q)
    # does the QUESTION state an expression outright, e.g. "12 + 35"
    if re.search(r"\d\s*[+\-*/x]\s*\d", q):
        expressions_in_text += 1
    found1 = any(abs(v - want) < 1e-6 for v in vs)
    found2 = found3 = False
    if len(vs) >= 2:
        for a, b in product(vs, vs):
            for op in (a + b, a - b, a * b, (a / b if b else None)):
                if op is not None and abs(op - want) < 1e-6:
                    found2 = True
                    break
            if found2:
                break
    if len(vs) >= 3 and not found2:
        for a, b, c in product(vs, vs, vs):
            for m1 in (a + b, a - b, a * b, (a / b if b else None)):
                if m1 is None:
                    continue
                for m2 in (m1 + c, m1 - c, m1 * c, (m1 / c if c else None)):
                    if m2 is not None and abs(m2 - want) < 1e-6:
                        found3 = True
                        break
                if found3:
                    break
            if found3:
                break
    reach1 += found1
    reach2 += found2
    reach3 += found3

n = len(held)
print("question already CONTAINS the answer as a number      : %d/%d = %.1f%%" % (reach1, n, 100.0 * reach1 / n))
print("answer reachable by ONE operation on two question nums: %d/%d = %.1f%%" % (reach2, n, 100.0 * reach2 / n))
print("answer reachable by TWO chained operations            : %d/%d = %.1f%%" % (reach3, n, 100.0 * reach3 / n))
print("questions that state an expression like '12 + 35'     : %d/%d = %.1f%%" % (expressions_in_text, n, 100.0 * expressions_in_text / n))
print()
any_reach = max(reach1, reach2, reach3)
print("COMPOSER CEILING on this set with a perfect parser: at most %.1f%% (one or two operations on numbers present in the question)"
      % (100.0 * (reach1 + reach2 + reach3) / n))
