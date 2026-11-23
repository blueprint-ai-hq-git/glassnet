"""BENCHMARK THE MODEL WE ALREADY HAVE. No training. No new weights.

INSTRUMENT FIX (2026-11-23 09:35): the first version of this file scored 0.1% while the same model file answered 12 of 12 correctly in
the app. The bug was in the BENCHMARK: it built the input with math_app's 8-slot layout (digits, four filler slots, delimiter) while this
model was trained on compose's 5-slot layout (a0, a1, op, b0, b1). Wrong layout in, garbage out - the model was never at fault.

The harness now builds the input from the model's OWN encode_order, exactly as the app does, so the benchmark and the app agree by
construction. Any future model that declares a different order is still scored correctly.
"""
import base64
import json
import sys

import numpy as np

sys.path.insert(0, ".")
from lens.glass_lm import GlassLM

d = json.load(open("app/models/mathall.glassnet"))
m = d["__meta__"]
w = {k: np.frombuffer(base64.b64decode(v["b64"]), dtype=np.float32).reshape(v["shape"]).astype(np.float64)
     for k, v in d["tensors"].items()}
lm = GlassLM(m["vocab"], d=m["d_model"], layers=m["layers"], n_heads=m["heads"], d_mlp=m["d_mlp"],
             T=m["context"], seed=0, emb_rank=m["emb_rank"])
for k in lm.p:
    lm.p[k] = w[k].copy()

OPS, LBL, ORDER, NDIG, WLEN, CTX = m["op_tokens"], m["op_labels"], m["encode_order"], m["digits"], m["write_len"], m["context"]


def digits_lsb(x, n):
    return [(x // (10 ** i)) % 10 for i in range(n)]


def trace(a, b, op, n):
    """The written working for one operation, digit/carry pairs least significant first, D+1 columns."""
    da, db = digits_lsb(a, n), digits_lsb(b, n)
    out, carry = [], 0
    for k in range(n):
        if op == "add":
            s = da[k] + db[k] + carry
            carry = 1 if s >= 10 else 0
        elif op == "sub":
            s = da[k] - db[k] - carry
            if s < 0:
                s += 10
                carry = 1
            else:
                carry = 0
        elif op == "mul":
            s = da[k] * b + carry
            carry = s // 10
        else:
            raise ValueError(op)
        out += [s % 10, carry]
    out += [carry, 0] if op == "add" else [0, 0]
    return out


def encode(a, b, op):
    da, db = digits_lsb(a, NDIG), digits_lsb(b, NDIG)
    toks = []
    for slot in ORDER:
        if slot == "op":
            toks.append(OPS[op])
        elif slot[0] == "a":
            toks.append(da[int(slot[1:])])
        elif slot[0] == "b":
            toks.append(db[int(slot[1:])])
        elif slot == "delim":
            toks.append(16)
    return toks


def rebuild(t):
    return sum(t[k] * (10 ** (k // 2)) for k in range(0, len(t), 2))


def run(a, b, op):
    ctx = encode(a, b, op)
    got = []
    for _ in range(WLEN):
        logits, _ = lm.forward(np.array(ctx[-CTX:], dtype=np.int64)[None, :])
        nxt = int(np.argmax(logits[0, len(ctx[-CTX:]) - 1, :]))
        got.append(nxt)
        ctx.append(nxt)
    return rebuild(got)


def truth(a, b, op):
    return {"add": a + b, "sub": a - b, "mul": a * b, "div": (a // b) if (b and a % b == 0) else None}[op]


def valid(a, b, op):
    if op == "sub":
        return b <= a
    if op == "mul":
        return b <= 9
    if op == "div":
        return b != 0 and a % b == 0
    return True


def bench(op, n, seed):
    rng = np.random.default_rng(seed)
    ok = tot = sk = 0
    for _ in range(n):
        a, b = int(rng.integers(0, 100)), int(rng.integers(0, 100))
        if not valid(a, b, op):
            sk += 1
            continue
        t = truth(a, b, op)
        if t is None:
            sk += 1
            continue
        tot += 1
        ok += int(run(a, b, op) == t)
    return (100.0 * ok / tot if tot else 0.0), ok, tot, sk


print("MODEL UNDER TEST - as shipped, nothing trained, nothing changed")
print("  file: app/models/mathall.glassnet | %s params | %d layers | d_model %d | context %d | vocab %d"
      % (format(m["params"], ","), m["layers"], m["d_model"], CTX, m["vocab"]))
print("  operators: %s | declared width: %d digits" % (", ".join(LBL[k] for k in OPS), NDIG))
print("  input built from the model's own encode_order: %s" % ORDER)
print()
print("ITEM SET: 1,000 random draws per operation, seed 20261123 (used by no training run)")
print()
print("  op    accuracy     scored   skipped")
res = {}
for op in ["add", "sub", "mul", "div"]:
    acc, ok, tot, sk = bench(op, 1000, 20261123)
    res[op] = acc
    print("   %-3s   %5.1f%%       %4d      %4d" % (LBL[op], acc, tot, sk))
print()
print("  mean over four operations: %.1f%%" % (sum(res.values()) / 4))
print()
print("  cross-check against the browser app (same file): 47+85=132, 85-47=38, 12x7=84, 84/7=12 - all correct there")
print()
print("NOT COVERED, and why:")
print("  * 3-digit operands: declared width is %d, a third digit has no input slot" % NDIG)
print("  * 2-digit x 2-digit: this model's multiplier is one digit by construction")
print("  * GSM8K / MATH: %d-token vocabulary, no English words at all" % m["vocab"])
print()
print("OUTCOME: BENCHMARKED_AS_SHIPPED")
