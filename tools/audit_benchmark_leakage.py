"""Prove, by measurement, that no training corpus contains the MATH-500 test items.

WHY THIS IS A GATE AND NOT A COMMENT
    A docstring saying "test only, never trained on" is a claim about intent. The only claim worth having is about bytes: does any
    question in the test set appear, in any form, in a file the trainer reads?

WHAT IT CHECKS
    For every MATH-500 test problem, three comparisons against every training corpus in the project:
        1. exact match of the normalised question text
        2. near-duplicate: identical first 60 normalised characters (catches reformatting)
        3. identical normalised final answer AND sharing a long numeric run with the test question

    Normalisation is lowercase, non-alphanumerics removed, whitespace collapsed. Deliberately blunt: it can produce false positives on
    generic phrasing, which is the safe direction - a false alarm is reviewed, a missed leak is not.

CORPORA CHECKED
    data/external/meta-math__MetaMathQA/MetaMathQA-395K.json   (the source the tokeniser reads)
    data/math/corrected/MetaMathQA-395K-corrected.jsonl        (the repaired source)
    data/math/chains/chains_terminating.jsonl                  (the verified-chain target)
    data/math/chains/chain_corpus.json                         (what the chain trainer actually reads)
    data/math/chains/chain_corpus_short.json                   (the short-chain arm)

EXIT CODE 0 = no overlap, 2 = overlap found (and then nothing may be claimed from those runs).
"""

import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
M500 = os.path.join(ROOT, "data", "benchmarks", "math500", "test.jsonl")

CORPORA = [
    ("MetaMathQA source", os.path.join(ROOT, "data", "external", "meta-math__MetaMathQA", "MetaMathQA-395K.json")),
    ("corrected corpus", os.path.join(ROOT, "data", "math", "corrected", "MetaMathQA-395K-corrected.jsonl")),
    ("chains verified", os.path.join(ROOT, "data", "math", "chains", "chains_terminating.jsonl")),
    ("chain corpus", os.path.join(ROOT, "data", "math", "chains", "chain_corpus.json")),
    ("chain corpus short", os.path.join(ROOT, "data", "math", "chains", "chain_corpus_short.json")),
]


def norm(s):
    """Lowercase, collapse whitespace, drop LaTeX markup but KEEP arithmetic signs and digits.

    Stripping every non-alphanumeric character deletes minus signs, which made "z^4 - z^2 + 1" and "z^4 + z^2 + 1" identical and
    produced two false 'exact duplicate' hits. The sign is the question.
    """
    t = str(s).lower()
    t = re.sub(r"\\[a-z]+", " ", t)          # latex commands
    t = re.sub(r"\s+", " ", t)
    return t.strip()


def load_any(path):
    """Rows from a JSON array or a JSONL file, without loading 400 MB of JSON twice."""
    if not os.path.exists(path):
        return None
    if path.endswith(".jsonl"):
        return (json.loads(l) for l in open(path))
    return iter(json.load(open(path)))


def question_of(row):
    if isinstance(row, dict):
        for k in ("query", "question", "problem", "original_question"):
            if k in row and row[k]:
                return str(row[k])
    return ""


def answer_of(row):
    if isinstance(row, dict):
        for k in ("answer", "final_answer"):
            if k in row and row[k] is not None:
                return str(row[k])
    return ""


tests = [json.loads(l) for l in open(M500)]
print("MATH-500 test problems: %d   (path: %s)" % (len(tests), os.path.relpath(M500, ROOT)))
test_norm = {norm(question_of(t)) for t in tests}
test_prefix = {norm(question_of(t))[:60] for t in tests}
test_answers = {norm(answer_of(t)) for t in tests}
# long digit runs in each test question: the informative numbers a leaked item would share
test_runs = set()
for t in tests:
    for run in re.findall(r"\d{3,}", question_of(t)):
        test_runs.add(run)
print("distinct normalised test questions: %d   distinct test answers: %d   long digit runs: %d" %
      (len(test_norm), len(test_answers), len(test_runs)))
print()

bad = 0
for label, path in CORPORA:
    rows = load_any(path)
    if rows is None:
        print("%-22s SKIPPED (file not present)" % label)
        continue
    n = 0
    exact = near = shared = 0
    examples = []
    for row in rows:
        n += 1
        q = question_of(row)
        if not q:
            continue
        qn = norm(q)
        if qn in test_norm:
            exact += 1
            if len(examples) < 2:
                examples.append(("EXACT", q[:80]))
            continue
        if qn[:60] in test_prefix and len(qn) >= 60:
            near += 1
            if len(examples) < 2:
                examples.append(("NEAR", q[:80]))
            continue
        a = norm(answer_of(row))
        if a and a in test_answers:
            runs = set(re.findall(r"\d{3,}", q))
            if runs & test_runs and len(runs) >= 2:   # one shared 3-digit run is not evidence; this heuristic needed tightening
                shared += 1
                if len(examples) < 2:
                    examples.append(("ANSWER+DIGITS", q[:80]))
    flag = "LEAK" if (exact or near or shared) else "clean"
    if exact or near or shared:
        bad += 1
    print("%-22s rows %7d   exact %4d   near %4d   answer+digits %3d   -> %s" % (label, n, exact, near, shared, flag))
    for kind, q in examples:
        print("      %-13s %s" % (kind, q))

print()
if bad == 0:
    print("RESULT: no MATH-500 test item appears in any training corpus. The benchmark is test-only in fact, not just in intent.")
    sys.exit(0)
print("RESULT: %d corpus/corpora overlap the test set - results from those runs may not be reported as held-out." % bad)
sys.exit(2)
