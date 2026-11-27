"""Read what the chain-trained model ACTUALLY emits, before any score of it is believed.

WHY THIS EXISTS
    math_chains_ep10.npz scored MATH-500 1/500 = 0.2% and in-domain 0/300 = 0.0%. The architecture and vocabulary checked out
    (same six tensors, matching forward, matching token map) and per-token accuracy was a normal 35.60%, so a flat zero on the
    scored answer is suspicious: the scorer only counts a hit when the text contains "the answer is: <number>", and this corpus
    trained bare formula lines with a "#### N" tail. If the model never emits that phrase, the score is zero by CONSTRUCTION and
    says nothing about whether it can compute.

    So this prints raw generations. It does not score anything and it does not filter anything.
"""

import json
import os
import sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "lens", "scripts"))
import chat_data as cd

D = os.path.join(ROOT, "data", "math", "prepared_chains")
CK = os.environ.get("PROBE_CK") or os.path.join(ROOT, "lens", "runs", "chat", "math_chains_ep10.npz")
W = 32
MAXNEW = int(os.environ.get("PROBE_NEW", "60"))
NP = int(os.environ.get("PROBE_N", "5"))

vocab = json.load(open(os.path.join(D, "vocab_v12000.json")))
vmap = {w: i for i, w in enumerate(vocab)}
inv = {i: w for w, i in vmap.items()}

z = np.load(CK, allow_pickle=True)
emb, cW, cb, aW, ab = z["emb"], z["concept.W"], z["concept.b"], z["answer.W"], z["answer.b"]


def logits_of(ids):
    x = np.asarray([ids[-W:] + [0] * max(0, W - len(ids))], dtype=np.int64)
    flat = emb[x].reshape(1, W * emb.shape[1])
    c = 1.0 / (1.0 + np.exp(-(flat @ cW + cb)))
    return (c @ aW + ab)[0]


def generate(prompt, maxnew=MAXNEW):
    ids = [vmap.get(t, 0) for t in cd.tokenize(prompt.lower())]
    out = []
    for _ in range(maxnew):
        nxt = int(logits_of(ids).argmax())
        ids.append(nxt)
        w = inv.get(nxt, "?")
        out.append(w)
        if w in (".", "####") and len(out) > 20:
            break
    return " ".join(out)


# held-out conversations are the last 1,958 records of the chain corpus (the prep split is 95,967 train / 1,958 val)
recs = json.load(open(os.path.join(ROOT, "data", "math", "chains", "chain_corpus.json")))[-1958:]
print("held-out chain records available: %d   showing %d raw generations" % (len(recs), NP))
print("the scorer only counts a hit if 'the answer is: <number>' appears in this text.\n")

for r in recs[-NP:]:
    q = r["query"]
    ref = r["response"]
    print("=" * 100)
    print("QUESTION: %s" % q[:150])
    print("REFERENCE (first 2 lines): %s" % " | ".join(ref.splitlines()[:2]))
    gen = generate("Human: " + q + "\nAssistant: ")
    print("MODEL SAYS: %s" % gen[:400])
    print("contains 'the answer is': %s" % ("yes" if "the answer is" in gen.lower() else "NO"))
    print()


# ---- repetition-controlled generation, to separate "does not know" from "cannot stop" ----
def generate_rc(prompt, maxnew=MAXNEW, ban=8):
    """Greedy, but a token emitted in the last `ban` steps is masked out. This is a DECODING change only: the weights are untouched."""
    ids = [vmap.get(t, 0) for t in cd.tokenize(prompt.lower())]
    out = []
    recent = []
    for _ in range(maxnew):
        lg = logits_of(ids).copy()
        for t in set(recent[-ban:]):
            lg[t] = -1e9
        nxt = int(lg.argmax())
        ids.append(nxt)
        recent.append(nxt)
        out.append(inv.get(nxt, "?"))
    return " ".join(out)


if __name__ == "__main__" and os.environ.get("PROBE_COMPARE", "0") == "1":
    import re
    import json as _json
    NQ = int(os.environ.get("PROBE_NQ", "40"))
    greed = rc = 0
    greed_ans = rc_ans = 0
    for r in recs[-NQ:]:
        q = r["query"]
        ref = r["response"]
        m = re.findall(r"The answer is:\s*(-?[0-9]+)", ref)
        if not m:
            continue
        gold = m[-1]
        g = generate("Human: " + q + "\nAssistant: ")
        c = generate_rc("Human: " + q + "\nAssistant: ")
        greed += 1
        rc += 1
        if re.search(r"(?<![0-9])" + re.escape(gold) + r"(?![0-9])", g):
            greed_ans += 1
        if re.search(r"(?<![0-9])" + re.escape(gold) + r"(?![0-9])", c):
            rc_ans += 1
    print("questions compared: %d" % greed)
    print("  greedy             : gold answer appears in the text %d/%d = %.2f%%" % (greed_ans, greed, 100.0 * greed_ans / max(1, greed)))
    print("  repetition control : gold answer appears in the text %d/%d = %.2f%%" % (rc_ans, rc, 100.0 * rc_ans / max(1, rc)))


# ---- FAIR scoring: last number as the answer, plus calculator-verified steps in the generated text ----
if __name__ == "__main__" and os.environ.get("PROBE_FAIR", "0") == "1":
    import re
    sys.path.insert(0, ROOT)
    from lens.calc_tool import evaluate
    NQ = int(os.environ.get("PROBE_NQ", "40"))
    PAT = re.compile(r"(\d+)\s*([+\-*x/])\s*(\d+)\s*=\s*(\d+)")
    rows = []
    for r in recs[-NQ:]:
        q = r["query"]; ref = r["response"]
        m = re.findall(r"The answer is:\s*(-?[0-9]+)", ref)
        if not m:
            continue
        gold = int(m[-1])
        for policy, fn in (("greedy", generate), ("rep-control", generate_rc)):
            txt = fn("Human: " + q + "\nAssistant: ")
            nums = re.findall(r"-?\d+", txt)
            last = int(nums[-1]) if nums else None
            steps = PAT.findall(txt)
            verified = 0
            for a, op, b, stated in steps:
                v, why = evaluate(int(a), op, int(b))
                if why is None and v == int(stated):
                    verified += 1
            rows.append((policy, last == gold, len(steps), verified))
    for policy in ("greedy", "rep-control"):
        sel = [r for r in rows if r[0] == policy]
        n = max(1, len(sel))
        ans_ok = sum(1 for r in sel if r[1])
        step_rows = [r for r in sel if r[2] > 0]
        ver_rows = [r for r in sel if r[3] > 0]
        print("%-12s  last-number answer correct %d/%d = %.2f%%   emitted steps in %d/%d   with >=1 VERIFIED step in %d/%d = %.2f%%" %
              (policy, ans_ok, len(sel), 100.0 * ans_ok / n, len(step_rows), len(sel), len(ver_rows), len(sel), 100.0 * len(ver_rows) / n))


# ---- does the CALCULATOR rescue the model's own plan? take the model's operands, replace its arithmetic ----
if __name__ == "__main__" and os.environ.get("PROBE_REPAIR", "0") == "1":
    import re
    sys.path.insert(0, ROOT)
    from lens.calc_tool import evaluate
    NQ = int(os.environ.get("PROBE_NQ", "40"))
    PAT = re.compile(r"(\d+)\s*([+\-*x/])\s*(\d+)\s*=\s*(\d+)")
    base_ok = 0
    repaired_ok = 0
    n = 0
    for r in recs[-NQ:]:
        q = r["query"]; ref = r["response"]
        m = re.findall(r"The answer is:\s*(-?[0-9]+)", ref)
        if not m:
            continue
        gold = int(m[-1])
        txt = generate("Human: " + q + "\nAssistant: ")
        n += 1
        nums = re.findall(r"-?\d+", txt)
        last = int(nums[-1]) if nums else None
        if last == gold:
            base_ok += 1
        # repair: every emitted step keeps the MODEL's operands but takes the calculator's result
        steps = PAT.findall(txt)
        if not steps:
            continue
        a, op, b, stated = steps[-1]
        v, why = evaluate(int(a), op, int(b))
        if why is not None:
            continue
        if v == gold:
            repaired_ok += 1
    print("questions: %d" % n)
    print("  model alone, last-number answer correct        : %d/%d = %.2f%%" % (base_ok, n, 100.0 * base_ok / max(1, n)))
    print("  model's operands + CALCULATOR result, last step : %d/%d = %.2f%%" % (repaired_ok, n, 100.0 * repaired_ok / max(1, n)))
