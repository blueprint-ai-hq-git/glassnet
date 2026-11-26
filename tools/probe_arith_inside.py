"""WHERE DOES THE MATHS MODEL ACTUALLY FAIL: the sums inside the working, or the plan around them?

MATH-500 is 2.4% and in-domain held-out is 2.0%, so it produces the FORMAT of a worked solution with wrong content. Two very
different diagnoses fit that:

  (a) it cannot do the arithmetic it writes down, so every step drifts and the answer is noise by construction;
  (b) it can do the arithmetic, but it chooses the wrong quantities and operations, so a correct sum is applied to the wrong
      numbers.

This probe separates them on REAL training-distribution text. It finds every "<number> <op> <number> = <number>" that the corpus
itself states, hides the stated result, and asks the model for the ONE token where the result should be. Nothing is generated, so
nothing can drift: this is a single-token question with a verifiable right answer.

PREDICTION, WRITTEN BEFORE RUNNING: arithmetic accuracy at least 50%. The corpus is full of small-number sums and the model has
seen this format 31 million tokens worth, so single-token sums should be learned. If that holds, the 2% end-to-end failure is
diagnosis (b) - planning and quantity choice - and further arithmetic-heavy training would be wasted. FALSIFIER: if accuracy is
under 20%, the model cannot do the sums it writes and the next step must be arithmetic itself, not planning.
"""
import json
import os
import re
import sys

import numpy as np

PROJ = "/run/media/yahya/HARD DISK 4/GlassNet"
sys.path.insert(0, PROJ + "/lens/scripts")
import chat_data as cd

try:
    import cupy as xp
    BACKEND = "cupy"
except Exception:
    xp = np
    BACKEND = "numpy"

CK = PROJ + "/lens/runs/chat/math_explain_v2_ep3.npz"
VOCAB_DIR = PROJ + "/data/math/prepared_v2"
W = 32
MAX_ITEMS = int(os.environ.get("PROBE_N", "2000"))

vocab = json.load(open(VOCAB_DIR + "/vocab_v12000.json"))
vmap = {w: i for i, w in enumerate(vocab)}
z = np.load(CK, allow_pickle=True)
p = {k: xp.asarray(z[k]) for k in ("emb", "concept.W", "concept.b", "answer.W", "answer.b", "dmix")}


def forward(x):
    B = x.shape[0]
    flat = p["emb"][x].reshape(B, W * p["emb"].shape[1])
    c = 1.0 / (1.0 + xp.exp(-(flat @ p["concept.W"] + p["concept.b"])))
    logits = c @ p["answer.W"] + p["answer.b"]
    return logits + xp.maximum(flat @ p["dmix"], 0) @ p["emb"].T


# held-out BY ORIGINAL QUESTION, same rule the training split used, so these questions were never trained on
rows = json.load(open(PROJ + "/data/external/meta-math__MetaMathQA/MetaMathQA-395K.json"))[:150000]
groups = sorted({str(r.get("original_question", r.get("query", ""))).strip().lower() for r in rows})
val_groups = set(groups[-len(groups) // 50:])

pat = re.compile(r"(\d+)\s*([+\-*x/])\s*(\d+)\s*=\s*(\d+)")
items = []
for r in rows:
    oq = str(r.get("original_question", r.get("query", ""))).strip().lower()
    if oq not in val_groups:
        continue
    txt = str(r.get("response", ""))
    for m in pat.finditer(txt):
        a, op, b, c = m.group(1), m.group(2), m.group(3), m.group(4)
        prefix = txt[:m.start(4)]
        # the statement must be true, or the corpus is the thing that is wrong
        try:
            av, bv, cv = int(a), int(b), int(c)
            ok = {"+": av + bv, "-": av - bv, "*": av * bv, "x": av * bv,
                  "/": (av / bv if bv else 1e9)}[op]
            if abs(ok - cv) > 1e-9:
                continue
        except Exception:
            continue
        items.append((prefix, c))
        if len(items) >= MAX_ITEMS:
            break
    if len(items) >= MAX_ITEMS:
        break

print("state-part sums found in HELD-OUT questions: %d" % len(items))
if not items:
    print("no items, nothing to measure")
    raise SystemExit(0)

correct = 0
by_op = {}
examples = []
xs, wants = [], []
for prefix, want in items:
    ids = [vmap.get(t, 0) for t in cd.tokenize(prefix.lower())][-W:]
    xs.append([0] * (W - len(ids)) + ids)
    wants.append(vmap.get(want, 0))

for i in range(0, len(xs), 200):
    xb = xp.asarray(np.asarray(xs[i:i + 200], dtype=np.int64))
    am = forward(xb).argmax(axis=1)
    pred = np.asarray(am.get() if hasattr(am, "get") else am)
    for j, pr in enumerate(pred):
        want = wants[i + j]
        ok = int(pr) == int(want)
        correct += ok
        op = pat.search(items[i + j][0][-80:] if items[i + j][0] else "")
        key = op.group(2) if op else "?"
        by_op.setdefault(key, [0, 0])
        by_op[key][0] += ok
        by_op[key][1] += 1
        if len(examples) < 5:
            examples.append({"prefix_tail": items[i + j][0][-70:], "want": vocab[int(want)],
                             "got": vocab[int(pr)], "correct": bool(ok)})

acc = correct / len(items)
print("=== ARITHMETIC INSIDE THE WORKING (single token, no generation) ===")
print("stated sums tested: %d   model got: %d   accuracy: %.1f%%" % (len(items), correct, 100 * acc))
print("by operator:", {k: "%d/%d" % (v[0], v[1]) for k, v in sorted(by_op.items())})
print()
print("examples:")
for e in examples:
    print("  ...%s | wanted %r, said %r | %s" % (e["prefix_tail"], e["want"], e["got"], "OK" if e["correct"] else "WRONG"))
print()
if acc >= 0.5:
    print("VERDICT: the sums are learned (%.1f%%). The 2%% end-to-end failure is PLANNING - which quantities and which operations -"
          " not arithmetic. Training more arithmetic would buy nothing; the next lever is step-level structure." % (100 * acc))
elif acc < 0.2:
    print("VERDICT: the model cannot do the sums it writes (%.1f%%). FALSIFIER FIRED on my prediction. Arithmetic itself is the"
          " next lever, not planning." % (100 * acc))
else:
    print("VERDICT: partial arithmetic (%.1f%%) - neither clean diagnosis. Report both as contributing." % (100 * acc))
json.dump({"n": len(items), "correct": correct, "acc": acc,
           "by_op": {k: {"correct": v[0], "n": v[1]} for k, v in by_op.items()}, "examples": examples},
          open(PROJ + "/lens/runs/ARITH-INSIDE.json", "w"), indent=1)
print("saved lens/runs/ARITH-INSIDE.json")
