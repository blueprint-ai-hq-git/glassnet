"""Does our local maths data actually carry WORKED STEPS, which is what "explain the problem" needs?"""
import json
import re

P = "/run/media/yahya/HARD DISK 4/GlassNet"
path = P + "/data/external/meta-math__MetaMathQA/MetaMathQA-395K.json"
rows = json.load(open(path))
print("records:", len(rows))
print("keys:", list(rows[0].keys()))
print()
print("=== one full example, to see exactly what a reader would get ===")
for k, v in rows[0].items():
    print("--- %s ---" % k)
    print(str(v)[:600])
print()
def markers(a):
    a = str(a)
    return a.count("=") + a.count("\n")
sub = rows[:20000]
counts = [markers(r.get("response", "")) for r in sub]
worked = sum(1 for c in counts if c >= 3)
print("of the first 20,000 answers:")
print("  with at least 3 working markers (= or newline): %d (%.1f%%)" % (worked, 100.0 * worked / len(sub)))
print("  mean working markers per answer: %.1f" % (sum(counts) / len(counts)))
lens = [len(str(r.get("response", "")).split()) for r in rows[:5000]]
print("  mean answer length: %.0f words" % (sum(lens) / len(lens)))
qs = [len(str(r.get("query", "")).split()) for r in rows[:5000]]
print("  mean question length: %.0f words" % (sum(qs) / len(qs)))
ops = {"+": 0, "x": 0, "add": 0, "subtract": 0, "divide": 0, "multipl": 0, "algebra": 0, "equation": 0}
low = [str(r.get("query", "")).lower() for r in rows[:50000]]
for k in ops:
    ops[k] = sum(1 for q in low if k in q)
print("  question keyword counts in first 50,000:", ops)
