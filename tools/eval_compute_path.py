"""DOES FIXING THE ARITHMETIC FIX THE ANSWERS? Same model, same prompts, ONE change.

The probe (tools/probe_arith_inside.py) showed the model gets 4.6% of the sums it writes correct. This run keeps the model exactly
as it is and changes only ONE thing: when the text so far ends in "<number> <op> <number> =", the next token is not predicted, it
is COMPUTED by exact integer arithmetic and written in. Everything else is ordinary greedy generation.

That is not a trick to inflate a score, it is the experiment that separates two claims:
  * if end-to-end answer accuracy rises, arithmetic was the binding constraint and the compute route is the fix;
  * if it does not move, arithmetic was never the thing standing between this model and a right answer, and the plan is the whole
    problem.

Exact integer arithmetic only: + - * and exact division when it divides evenly, otherwise a fraction left for the model. No floats,
so a rounded result can never be mistaken for an exact one.

PREDICTION, WRITTEN BEFORE RUNNING: in-domain held-out answer accuracy rises from 2.0% to at least 6%, and MATH-500 rises from
2.4% to at least 3.0%. FALSIFIER: if both stay within 0.5 points of the previous run, arithmetic is NOT the end-to-end constraint
and the compute path must be abandoned as the next lever, with the plan named as the problem instead.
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
MAXNEW = int(os.environ.get("EVAL_MAXNEW", "120"))
BATCH = int(os.environ.get("EVAL_BATCH", "100"))
OUT = PROJ + "/lens/runs/COMPUTE-PATH-EVAL.json"

vocab = json.load(open(VOCAB_DIR + "/vocab_v12000.json"))
vmap = {w: i for i, w in enumerate(vocab)}
z = np.load(CK, allow_pickle=True)
p = {k: xp.asarray(z[k]) for k in ("emb", "concept.W", "concept.b", "answer.W", "answer.b", "dmix")}
TAIL = re.compile(r"(\d+)\s*([+\-*x/])\s*(\d+)\s*=\s*$")


def forward(x):
    B = x.shape[0]
    flat = p["emb"][x].reshape(B, W * p["emb"].shape[1])
    c = 1.0 / (1.0 + xp.exp(-(flat @ p["concept.W"] + p["concept.b"])))
    logits = c @ p["answer.W"] + p["answer.b"]
    return logits + xp.maximum(flat @ p["dmix"], 0) @ p["emb"].T


def compute(txt):
    """Exact integer result for a trailing '<a> <op> <b> =', or None when it is not exact."""
    m = TAIL.search(txt)
    if not m:
        return None
    a, op, b = int(m.group(1)), m.group(2), int(m.group(3))
    if op == "+":
        return str(a + b)
    if op == "-":
        return str(a - b)
    if op in ("*", "x"):
        return str(a * b)
    if op == "/":
        return str(a // b) if b and a % b == 0 else None
    return None


def generate(prompts, use_compute):
    seqs = []
    for pr in prompts:
        ids = [vmap.get(t, 0) for t in cd.tokenize(pr.lower())][-W:]
        seqs.append([0] * (W - len(ids)) + ids)
    out = [[] for _ in prompts]
    texts = [pr for pr in prompts]
    done = [False] * len(prompts)
    injected = 0
    for _ in range(MAXNEW):
        x = xp.asarray(np.asarray([s[-W:] for s in seqs], dtype=np.int64))
        am = forward(x).argmax(axis=1)
        nxt = np.asarray(am.get() if hasattr(am, "get") else am)
        for i in range(len(seqs)):
            if done[i]:
                continue
            t = int(nxt[i])
            if use_compute:
                r = compute(texts[i].rstrip() + " ")
                if r is not None and r in vmap:
                    t = vmap[r]
                    injected += 1
            seqs[i].append(t)
            out[i].append(t)
            texts[i] = texts[i] + " " + vocab[t]
            if t == 0 and len(out[i]) > 3 and out[i][-3] == 0:
                done[i] = True
        if all(done):
            break
    return out, injected


def decode(ids):
    return " ".join(vocab[t] for t in ids if t > 0)


def norm(s):
    s = str(s).strip().replace("\\left", "").replace("\\right", "").replace("$", "").replace("\\,", "")
    s = re.sub(r"\\boxed\{(.*)\}", r"\1", s)
    return s.strip().rstrip(".").replace(" ", "")


def answer_of(text):
    t = text.lower()
    m = re.search(r"the answer is\s*:?\s*(.{1,40})", t)
    if m:
        return norm(m.group(1))
    nums = re.findall(r"-?\d+(?:\.\d+)?", t)
    return norm(nums[-1]) if nums else norm(t.split()[-1] if t.split() else "")


def same(a, b):
    a, b = norm(a), norm(b)
    if a == b:
        return True
    try:
        return abs(float(a) - float(b)) < 1e-6
    except Exception:
        return False


def run(items, label, use_compute):
    correct, tot_inj = 0, 0
    shown = []
    for i in range(0, len(items), BATCH):
        chunk = items[i:i + BATCH]
        outs, inj = generate(["Human: %s\n\nAssistant:" % it["problem"] for it in chunk], use_compute)
        tot_inj += inj
        for it, ids in zip(chunk, outs):
            text = decode(ids)
            ok = same(answer_of(text), it["answer"])
            correct += int(ok)
            if len(shown) < 2:
                shown.append({"generated": text[:200], "extracted": answer_of(text),
                              "reference": it["answer"], "correct": ok})
    acc = correct / max(1, len(items))
    print("%-42s %4d/%-4d = %5.1f%%   (arithmetic written in: %d times)"
          % (label, correct, len(items), 100 * acc, tot_inj), flush=True)
    return acc, correct, len(items), shown


m500 = [json.loads(l) for l in open("/tmp/math500_test.jsonl")]
rows = json.load(open(PROJ + "/data/external/meta-math__MetaMathQA/MetaMathQA-395K.json"))[:150000]
groups = sorted({str(r.get("original_question", r.get("query", ""))).strip().lower() for r in rows})
val_groups = set(groups[-len(groups) // 50:])
held = [{"problem": r["query"],
         "answer": re.split("the answer is:", str(r.get("response", "")), flags=re.I)[-1].strip()}
        for r in rows if str(r.get("original_question", r.get("query", ""))).strip().lower() in val_groups][:300]

print("=== COMPUTE PATH: identical model, arithmetic computed instead of predicted ===")
a_m, c_m, n_m, sh_m = run(m500, "MATH-500", True)
a_i, c_i, n_i, sh_i = run(held, "MetaMathQA held-out (in-domain)", True)
json.dump({"math500": {"acc": a_m, "correct": c_m, "n": n_m, "examples": sh_m},
           "indomain": {"acc": a_i, "correct": c_i, "n": n_i, "examples": sh_i},
           "previous": {"math500": 0.024, "indomain": 0.020}}, open(OUT, "w"), indent=1)
print()
print("previous run, same model, arithmetic PREDICTED: MATH-500 2.4%, in-domain 2.0%")
print("VERDICT:")
if a_i - 0.020 >= 0.005 or a_m - 0.024 >= 0.005:
    print("  ARITHMETIC WAS THE CONSTRAINT: computing the sums moves end-to-end answer accuracy, so the compute route is the fix.")
else:
    print("  FALSIFIER FIRED: fixing the arithmetic moves nothing end-to-end. Arithmetic was never the thing standing between"
          " this model and a right answer; the PLAN is, and further arithmetic work buys nothing.")
print("saved " + OUT)
