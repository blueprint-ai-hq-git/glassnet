"""CAN THE VOCABULARY EVEN REPRESENT THE NUMBERS? The arithmetic probe found "4 * 6000 =" answered <unk>.

The vocabulary is 12,000 word-unit tokens built from the corpus by frequency, from TRAIN text only. A long number is a single
token in this scheme, so a number that never appears often enough in training simply does not exist as a token. If the numbers a
solution needs are missing, the model cannot produce them no matter how hard it trains - that is a representational cap, not a
learning failure, and the compound numbers multiply it because every intermediate result needs its own token.

This measures exactly that, on the same corpus and vocabulary the solver used.
"""
import json
import re
import sys
from collections import Counter

P = "/run/media/yahya/HARD DISK 4/GlassNet"
sys.path.insert(0, P + "/lens/scripts")
import chat_data as cd

vocab = json.load(open(P + "/data/math/prepared_v2/vocab_v12000.json"))
vset = set(vocab)
rows = json.load(open(P + "/data/external/meta-math__MetaMathQA/MetaMathQA-395K.json"))[:150000]

# every number the solutions actually write
nums = Counter()
for r in rows:
    for m in re.finditer(r"\d[\d,]*", str(r.get("response", ""))):
        nums[m.group(0).replace(",", "")] += 1
total = sum(nums.values())
missing = {n: c for n, c in nums.items() if n not in vset}
miss_tok = sum(missing.values())
print("numbers written by the solutions: %d occurrences, %d distinct" % (total, len(nums)))
print("distinct numbers MISSING from the vocabulary: %d (%.1f%%)" % (len(missing), 100.0 * len(missing) / max(1, len(nums))))
print("number OCCURRENCES that cannot be written: %d = %.2f%% of all number occurrences" % (miss_tok, 100.0 * miss_tok / total))
print()
buckets = {"1 digit": [], "2 digits": [], "3 digits": [], "4 digits": [], "5+ digits": []}
for n, c in nums.items():
    k = "1 digit" if len(n) == 1 else ("2 digits" if len(n) == 2 else ("3 digits" if len(n) == 3 else ("4 digits" if len(n) == 4 else "5+ digits")))
    buckets[k].append((n in vset, c))
print("%-10s %8s %10s %12s" % ("length", "distinct", "occurs", "missing occ"))
for k, v in buckets.items():
    occ = sum(c for _, c in v)
    mo = sum(c for ok, c in v if not ok)
    print("%-10s %8d %10d %11.1f%%" % (k, len(v), occ, 100.0 * mo / max(1, occ)))
print()
print("answers of the FIRST 200 held-out-style questions that are a pure number:")
n_ans, n_missing = 0, 0
for r in rows:
    a = re.split("the answer is:", str(r.get("response", "")), flags=re.I)[-1].strip()
    if re.fullmatch(r"-?\d[\d,]*", a or ""):
        n_ans += 1
        if a.replace(",", "") not in vset:
            n_missing += 1
    if n_ans >= 200:
        break
print("  %d of %d (%.1f%%) have a final answer the vocabulary cannot write at all"
      % (n_missing, n_ans, 100.0 * n_missing / max(1, n_ans)))
print()
print("examples of missing numbers, most frequent first:", list(missing.items())[:12])
