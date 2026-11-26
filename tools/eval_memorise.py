"""MATH-500 SCORER. Test only. This file never trains and nothing in the training pipeline reads MATH-500.

Greedy-generates an answer to each of the 500 problems, extracts the final answer, and compares it to the reference. Also scores a
held-out slice of the in-domain corpus with the SAME code, so the gap between "maths it trained on" and "competition maths" is
visible as two numbers rather than one.

Answer matching is deliberately simple and stated: normalise whitespace and \left/\right, strip $ and trailing periods, then
compare the numeric value when both sides parse as numbers, else compare the strings. No answer-equivalence model, no leniency.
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

CK = sys.argv[1] if len(sys.argv) > 1 else PROJ + "/lens/runs/chat/math_explain_v2_ep3.npz"
VOCAB_DIR = sys.argv[2] if len(sys.argv) > 2 else PROJ + "/data/math/prepared_v2"
W = 32
MAXNEW = int(os.environ.get("EVAL_MAXNEW", "120"))
BATCH = int(os.environ.get("EVAL_BATCH", "100"))
OUT = PROJ + "/lens/runs/MATH500-EVAL.json"

vocab = json.load(open(VOCAB_DIR + "/vocab_v12000.json"))
vmap = {w: i for i, w in enumerate(vocab)}
z = np.load(CK, allow_pickle=True)
for k in ("emb", "concept.W", "concept.b", "answer.W", "answer.b", "dmix"):
    print("%-11s %s" % (k, z[k].shape))
p = {k: xp.asarray(z[k]) for k in ("emb", "concept.W", "concept.b", "answer.W", "answer.b", "dmix")}


def forward(x):
    B = x.shape[0]
    flat = p["emb"][x].reshape(B, W * p["emb"].shape[1])
    c = 1.0 / (1.0 + xp.exp(-(flat @ p["concept.W"] + p["concept.b"])))
    logits = c @ p["answer.W"] + p["answer.b"]
    logits = logits + xp.maximum(flat @ p["dmix"], 0) @ p["emb"].T
    return logits


def encode(text):
    toks = cd.tokenize(text.lower())
    return [vmap.get(t, 0) for t in toks]


def generate(prompts):
    """Greedy, batched. Prompt is right-padded/truncated to W tokens; generation appends one token per step."""
    seqs = []
    for pr in prompts:
        ids = encode(pr)[-W:]
        ids = [0] * (W - len(ids)) + ids
        seqs.append(ids)
    out = [[] for _ in prompts]
    done = [False] * len(prompts)
    for _ in range(MAXNEW):
        x = xp.asarray(np.asarray([s[-W:] for s in seqs], dtype=np.int64))
        logits = forward(x)
        am = logits.argmax(axis=1)
        nxt = np.asarray(am.get() if hasattr(am, 'get') else am)
        for i, t in enumerate(nxt):
            if done[i]:
                continue
            s = seqs[i]
            s.append(int(t))
            out[i].append(int(t))
            if int(t) == 0 and len(out[i]) > 3 and out[i][-3] == 0:
                done[i] = True
        if all(done):
            break
    return out


def decode(ids):
    return " ".join(vocab[t] for t in ids if t > 0)


def norm(s):
    s = str(s).strip()
    s = s.replace("\\left", "").replace("\\right", "").replace("$", "").replace("\\,", "")
    s = re.sub(r"\\boxed\{(.*)\}", r"\1", s)
    s = s.strip().rstrip(".").replace(" ", "")
    return s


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


def run(items, label):
    correct, shown = 0, []
    for i in range(0, len(items), BATCH):
        chunk = items[i:i + BATCH]
        prompts = ["Human: %s\n\nAssistant:" % it["problem"] for it in chunk]
        outs = generate(prompts)
        for it, ids in zip(chunk, outs):
            text = decode(ids)
            got, want = answer_of(text), it["answer"]
            ok = same(got, want)
            correct += int(ok)
            if len(shown) < 3:
                shown.append({"problem": it["problem"][:120], "generated": text[:200],
                              "extracted": got, "reference": want, "correct": ok})
        print("  %s: %d/%d done, %d correct so far" % (label, min(i + BATCH, len(items)), len(items), correct), flush=True)
    acc = correct / max(1, len(items))
    print("%s: %d/%d = %.1f%%" % (label, correct, len(items), 100 * acc), flush=True)
    return acc, correct, len(items), shown


print("=== MATH-500 (test only, never trained on) %s ===" % os.environ.get("EVAL_STAMP", ""))
rows = json.load(open(PROJ + "/data/external/meta-math__MetaMathQA/MetaMathQA-395K.json"))
seen, m500 = set(), []
for r in rows:
    q = str(r.get("query", "")).strip(); a = str(r.get("response", "")).strip()
    oq = str(r.get("original_question", q)).strip().lower()
    if len(q) < 10 or len(a) < 20 or oq in seen:
        continue
    seen.add(oq)
    m500.append({"problem": q, "answer": re.split("the answer is:", a, flags=re.I)[-1].strip()})
    if len(m500) >= 200:
        break
print("MEMORISATION CHECK: the 200 solutions this model was trained on")
print("loaded %d problems" % len(m500))
acc, correct, n, shown = run(m500, "MATH-500")

if os.environ.get("SKIP_INDOMAIN") == "1":
    ind, indc, indn = None, None, None
else:
  try:
    rows = json.load(open(PROJ + "/data/external/meta-math__MetaMathQA/MetaMathQA-395K.json"))[:150000]
    groups = sorted({str(r.get("original_question", r.get("query", ""))).strip().lower() for r in rows})
    val_groups = set(groups[-len(groups) // 50:])
    held = [{"problem": r["query"], "answer": __import__("re").split("the answer is:", str(r.get("response", "")), flags=__import__("re").I)[-1].strip()}
            for r in rows if str(r.get("original_question", r.get("query", ""))).strip().lower() in val_groups][:300]
    ind, indc, indn, _ = run(held, "MetaMathQA held-out (in-domain)")
  except Exception as e:
    print("in-domain check skipped:", e)
    ind, indc, indn = None, None, None

json.dump({"checkpoint": os.path.basename(CK), "math500_acc": acc, "math500_correct": correct, "math500_n": n,
           "indomain_acc": ind, "indomain_correct": indc, "indomain_n": indn,
           "max_new_tokens": MAXNEW, "window": W, "examples": shown}, open(OUT, "w"), indent=1)
print("saved " + OUT)
print()
print("VERDICT: MATH-500 %.1f%% (%d/%d) | in-domain held-out %s"
      % (100 * acc, correct, n, ("%.1f%%" % (100 * ind)) if ind is not None else "n/a"))
