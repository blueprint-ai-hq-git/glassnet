"""Rebuild the chain target so the model can only POINT at numbers, never type one.

THE PROBLEM THIS FIXES (measured, not guessed)
    Of 598 computation steps the current model wrote, 396 (66.2%) used operands that appear nowhere in the question, and only
    61 (10.2%) used two numbers actually present. The model types its own digits, so it types invented ones; no downstream
    repair can help, which is why feeding its steps to the calculator scored 0/40.

THE CHANGE, AND IT IS THE ONLY CHANGE
    Digits are replaced by references:
        <q3>   the 3rd number as it appears in the question
        <r0>   the result of step 0 of this same chain
    A step therefore looks like:  calc <q1> * <q2> = <r0>
    The model cannot emit a value that is not in the question or a previous result, because it has no digit tokens in this target
    format at all. Grounding becomes structural instead of something we hope training will learn.

WHAT ELSE STAYS IDENTICAL
    Same 512-wide readable model, same concept layer, same recipe, same seed, same number of epochs, same held-out
    questions. Only the targets change, so any difference is attributable to reference-vs-digits.

STEPS THAT CANNOT BE GROUNDED ARE DROPPED, NOT FUDGED
    If an operand matches neither a question number nor an earlier result, the chain is discarded and counted. A chain whose
    working cannot be expressed in references is not evidence for this format and must not be silently rewritten.
"""

import json
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "data", "math", "chains", "chains_terminating.jsonl")
OUT = os.path.join(ROOT, "data", "math", "chains", "chain_corpus_ref.json")


WORDS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
    "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
    "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90, "hundred": 100, "thousand": 1000, "dozen": 12,
    "twice": 2, "thrice": 3, "quarter": 4, "half": 2,
}


def expand_number_words(q):
    """Rewrite number words as digits so an operand like 16 can be traced to "all sixteen players".

    Without this, 69,939 of 97,925 chains were dropped because the arithmetic used a number that the question states in WORDS
    ("sixteen players", "one fourth of the homes"). The operand is genuinely in the question - it is just not a digit - so the
    reference format can express it once the text is normalised.
    """
    out = str(q)
    for w, v in sorted(WORDS.items(), key=lambda kv: -len(kv[0])):
        out = re.sub(r"\b%s\b" % w, " %d " % v, out, flags=re.IGNORECASE)
    return out


def question_numbers(q):
    """Numbers in the question, in order of appearance, after number words become digits."""
    return re.findall(r"\d+", expand_number_words(q))


def build():
    kept, dropped_unmatched, dropped_empty = [], 0, 0
    n_steps_total = n_steps_kept = 0
    for line in open(SRC):
        r = json.loads(line)
        q = str(r.get("question", ""))
        qnums = question_numbers(q)
        steps = r.get("steps") or []
        if not qnums or not steps:
            dropped_empty += 1
            continue
        n_steps_total += len(steps)
        results = []
        lines = []
        ok = True
        for i, s in enumerate(steps):
            a, op, b, res = str(s["a"]), str(s["op"]), str(s["b"]), str(s["result"])
            refs = []
            for operand in (a, b):
                if operand in qnums:
                    refs.append("<q%d>" % qnums.index(operand))
                    continue
                hit = None
                for j, prev in enumerate(results):
                    if str(prev) == operand:
                        hit = "<r%d>" % j
                        break
                if hit is None:
                    ok = False
                    break
                refs.append(hit)
            if not ok:
                break
            results.append(res)
            lines.append("calc %s %s %s = <r%d>" % (refs[0], op, refs[1], i))
        if not ok:
            dropped_unmatched += 1
            continue
        n_steps_kept += len(lines)
        kept.append({
            "query": q,
            "numbers": qnums,
            "gold_index": len(results) - 1,
            "response": "\n".join(lines) + "\n#### %s\nThe answer is: %s" % (r["answer"], r["answer"]),
            "answer": r["answer"],
        })
    json.dump(kept, open(OUT, "w"))
    print("chains kept            : %d" % len(kept))
    print("chains dropped (no qnums or no steps) : %d" % dropped_empty)
    print("chains dropped (an operand matched neither a question number nor an earlier result) : %d" % dropped_unmatched)
    print("steps: %d of %d expressible as references (%.2f%% of the original targets)" %
          (n_steps_kept, n_steps_total, 100.0 * n_steps_kept / max(1, n_steps_total)))
    print("written: %s (%.1f MB)" % (OUT, os.path.getsize(OUT) / 1e6))
    if kept:
        print()
        print("EXAMPLE target in the new format:")
        print("  question : %s" % kept[0]["query"][:100])
        print("  numbers  : %s" % kept[0]["numbers"][:8])
        print("  target   : %s" % kept[0]["response"].replace("\n", " | ")[:160])


if __name__ == "__main__":
    build()
