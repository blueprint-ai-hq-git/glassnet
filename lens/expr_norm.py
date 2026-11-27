"""Normalise the corpus's arithmetic notation before extracting steps.

WHY: measured, not guessed
    Only 45.19% of solutions with a verified step had a chain terminating on the graded answer. Sampling 1,200 of the failures showed
    four concrete obstacles rather than a vague "narrow regex":

        fraction in the tail          43.0%
        average / rate wording         8.3%
        percentage in the tail         6.9%
        everything else               41.8%   and the examples named the causes:
            "17 x $6 = $102"                     currency signs inside the expression
            "$<<160+20+14 = 34>>194"             MetaMathQA's own annotation block, misread as the value
            "$t = 3(28) + 4 = 84 + 4 = 88$"      implicit multiplication through parentheses
            remainder / modulo problems          an operation none of the four cells models

WHAT THIS MODULE DOES, ONE TRANSFORMATION AT A TIME
    1. removes currency signs and thousands separators so "17 x $6" becomes "17 x 6"
    2. rewrites an annotation block "EXPR = <<...>>VALUE" so VALUE is the stated result of EXPR (the block's own number is an internal
       note and is wrong often enough that trusting it is how the number 34 got paired with the answer 194)
    3. expands implicit multiplication "3(28)" to "3 * 28"

WHAT IT DOES NOT TOUCH
    fractions ("$\\\\frac{a}{b}$"), percentages, averages, remainders - those need arithmetic the four cells do not model, and pretending
    to parse them would put unverified steps into a training target.

PREDICTION for the re-measured terminus rate after normalisation: >= 60.00% (was 45.19%).
FALSIFIER: < 50.00% means notation was not the main obstacle and the chain target must stay at the 71,323 self-consistent records.
"""

import re

_ANNOT = re.compile(r"=\s*<<([^>]*)>>\s*\$?([\-]?[0-9][0-9,\.]*)")
_IMPLICIT = re.compile(r"(\d)\s*\(\s*(\d+)\s*\)")


def normalise(text):
    """Return text with the three transformations applied, plus counts, so the caller can report what changed."""
    counts = {"currency": 0, "annotation": 0, "implicit": 0}
    t = str(text)

    # 1. annotation blocks first, while the "=" and ">>" are still adjacent in the original layout
    def fix_annot(m):
        counts["annotation"] += 1
        return "= " + m.group(2)          # keep the value that follows the block as the stated result
    t = _ANNOT.sub(fix_annot, t)
    t = re.sub(r"<<[^>]*>>", "", t)        # any remaining blocks are internal notes, drop them

    # 2. currency signs and thousands separators
    before = t
    t = t.replace("$", "")
    t = re.sub(r"(?<=\d),(?=\d{3}\b)", "", t)
    if t != before:
        counts["currency"] += 1

    # 3. implicit multiplication through parentheses
    def fix_impl(m):
        counts["implicit"] += 1
        return "%s * %s" % (m.group(1), m.group(2))
    t = _IMPLICIT.sub(fix_impl, t)
    return t, counts


if __name__ == "__main__":
    tests = [
        "17 x $6 = $102",
        "$160 + $20 + $14 = $<<160+20 + 14 = 34>>194",
        "$t = 3(28) + 4 = 84 + 4 = \\boxed{88}$",
        "1,250 + 750 = 2,000",
    ]
    for s in tests:
        out, c = normalise(s)
        print("IN : %s" % s)
        print("OUT: %s   %s" % (out, c))
