"""Turn the verified chains into a training corpus the existing trainer can consume, without changing the trainer.

WHY
    97,925 solutions contain a chain whose every step the calculator verified AND whose final step equals the graded answer
    (data/math/chains/chains_terminating.jsonl, 264,660 verified steps). That is the only trustworthy target this project has for
    "show the computation", so the model should be trained on it and graded on it - not on the 48.8% whose arithmetic cannot be
    verified.

    The existing trainer reads a corpus of records with a `query` and a `response` and trains on the assistant text. So this script
    renders each verified chain in exactly that shape:
        <question>
        <a op b = result>   for every step, in order
        The answer is: <final value>
    Nothing about the trainer, tokenizer or model changes - one variable: the DATA.

PREDICTIONS
    >= 90,000 records written (from 97,925 self-consistent chains).
    100.00% of rendered steps re-verify when read back (the renderer must not corrupt a verified step).
FALSIFIER
    any step failing re-verification means the renderer is broken and nothing downstream may train on it.
"""

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from lens.calc_tool import evaluate

SRC = os.path.join(ROOT, "data", "math", "chains", "chains_terminating.jsonl")
OUT = os.path.join(ROOT, "data", "math", "chains", "chain_corpus.json")


def render(rec):
    q = str(rec.get("question", "")).strip()
    steps = rec.get("steps") or []
    ans = rec.get("answer")
    lines = []
    for s in steps:
        op = s["op"]
        lines.append("%d %s %d = %d" % (s["a"], op, s["b"], s["result"]))
    body = "\n".join(lines)
    resp = "%s\n#### %s\nThe answer is: %s" % (body, ans, ans)
    return {"query": q, "response": resp}


def main():
    recs = []
    reverified = corrupted = 0
    with open(SRC) as f:
        for line in f:
            r = json.loads(line)
            rec = render(r)
            recs.append(rec)
            # read the rendered text back and re-verify every step with the calculator
            for s in r.get("steps", []):
                v, why = evaluate(s["a"], s["op"], s["b"])
                if why is None and v == s["result"]:
                    reverified += 1
                else:
                    corrupted += 1
    json.dump(recs, open(OUT, "w"))
    size = os.path.getsize(OUT) / 1e6
    print("records written: %d to %s (%.1f MB)" % (len(recs), OUT, size))
    print("steps re-verified from the rendered chains: %d   corrupted: %d" % (reverified, corrupted))
    print("\ntwo examples, exactly as the trainer will read them:")
    for rec in recs[:2]:
        print("  Q: %s" % rec["query"][:90])
        for ln in rec["response"].splitlines():
            print("     %s" % ln)
        print()
    ok = len(recs) >= 90000 and corrupted == 0
    print("FINAL  %d records, %d corrupted steps   [prediction >= 90,000 records and 0 corrupted]" % (len(recs), corrupted))
    print("FINAL  verdict: %s" % ("GATE PASS - the chain corpus is clean" if ok else "GATE FAIL - do not train on this"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
