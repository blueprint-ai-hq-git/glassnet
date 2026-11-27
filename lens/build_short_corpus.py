"""Restrict the chain corpus to SHORT chains (1-2 verified steps) to isolate composition from capacity.

WHY: at n=200 the verified-step rate fell monotonically with chain length (3-step 25.93 pc, 4-step 21.43, 5-step 13.33), which says
error compounds across steps. If the model is trained ONLY on 1-2 step chains and still cannot verify a step, the limit is capacity or
learning, not composition; if it then verifies steps often, composition is confirmed as the limit and short-chain competence is real.
"""
import json, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
src = os.path.join(ROOT, "data", "math", "chains", "chains_terminating.jsonl")
out = os.path.join(ROOT, "data", "math", "chains", "chain_corpus_short.json")
keep = []
for line in open(src):
    r = json.loads(line)
    if 1 <= len(r.get("steps", [])) <= 2:
        keep.append({"query": r["question"],
                     "response": "\n".join("%d %s %d = %d" % (s["a"], s["op"], s["b"], s["result"]) for s in r["steps"])
                                 + "\n#### %s\nThe answer is: %s" % (r["answer"], r["answer"])})
json.dump(keep, open(out, "w"))
print("short chains written: %d to %s (%.1f MB)" % (len(keep), out, os.path.getsize(out) / 1e6))
