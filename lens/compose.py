"""CAN IT DO "2 + 2 x 4" WHEN IT ONLY EVER LEARNED SINGLE OPERATIONS?

WHY THIS EXISTS (2026-11-23 07:05): the owner asked the sharpest question of the project so far - can it do a WHOLE expression,
mixing operations, without ever being trained on mixed expressions? That is the difference between learning four procedures and
learning arithmetic.

THE DESIGN, and why it is honest:
  1. ONE model, trained on SINGLE operations only: `a OP b`. The operator is given as a token in the input, so the same weights must
     handle all four. It is never shown two operators in one expression.
  2. To evaluate `a OP1 b OP2 c` the SAME model is applied TWICE, writing its intermediate answer in between - which is exactly the
     written-working discovery from yesterday: give it somewhere to put the intermediate and it can chain steps.
  3. Operator precedence is handled OUTSIDE the model by the caller (a calculator shell does the same thing); the model's job is to
     compute one binary operation correctly when told which one. Nothing is trained on compositions.

  Trained ops:  a (2 digits) + b (2 digits)   a - b   a x b (b is one digit)   a / b (b is one digit, exact only)
  Written trace: least significant column first, the same convention as every earlier result.

PREDICTIONS, WRITTEN BEFORE THE RUN:
  P1 single operations: >= 90% exact on 500 held-out problems for every operator.
  P2 composition: `a OP1 b OP2 c` evaluated by two applications of the SAME model reaches >= 80% exact on expressions it never saw.
FALSIFIER: composition below 50% while single operations pass -> the model learns four separate procedures and cannot chain them, and
  the honest claim is "single operations only" - which is still a real result, but a much smaller one.
"""
import argparse
import os
import sys
import time

import numpy as np

ROOT = os.environ.get("GLASSNET_ROOT") or os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from lens.glass_lm import GlassLM, Momentum

N_DIG = 10
OP_ADD, OP_SUB, OP_MUL, OP_DIV = 10, 11, 12, 13
OPS = [OP_ADD, OP_SUB, OP_MUL, OP_DIV]
NOISE0 = 14
N_NOISE = 4
PAD = 40
V = PAD + 1

D = 2                      # digits per operand for + and -
TA = 6                     # a(2) op b(2) then written: 2 digits + final carry, twice = 6 tokens max
T = 6 + TA                 # context: input 5 tokens (a a op b b) + written trace


def digits_lsb(x, n):
    return [(x // (10 ** i)) % 10 for i in range(n)]


# ALL FOUR TRACES ARE NOW THE SAME LENGTH AND THE SAME CONVENTION (2026-11-23 07:15): [digit][carry] pairs, THREE pairs, where the
# third "digit" is the leading digit of the answer. The first version had addition putting its final carry in a CARRY slot while
# multiplication put it in a DIGIT slot, so one rebuild rule could not read both - the data check caught it as "75 + 95 rebuilt 70".
LEAD = 3


def trace_add(a, b, n):
    out = []
    carry = 0
    da, db = digits_lsb(a, n), digits_lsb(b, n)
    for k in range(n):
        s = da[k] + db[k] + carry
        out += [s % 10, carry]
        carry = s // 10
    out += [carry, 0]                              # the final carry IS the leading digit
    return out


def trace_sub(a, b, n):
    out = []
    borrow = 0
    da, db = digits_lsb(a, n), digits_lsb(b, n)
    for k in range(n):
        v = da[k] - db[k] - borrow
        if v < 0:
            v += 10
            borrow = 1
        else:
            borrow = 0
        out += [v, borrow]
    out += [0, 0]                                  # a difference of two 2-digit numbers has no third digit
    return out


def trace_mul(a, b, n):
    out = []
    carry = 0
    da = digits_lsb(a, n)
    for k in range(n):
        s = da[k] * b + carry
        out += [s % 10, (s // 10)]
        carry = s // 10
    # MY OWN EDIT DROPPED THIS LINE (2026-11-23 07:18): when the padding block was added, `out += [carry, 0]` was deleted with it, so
    # multiplication never wrote its leading digit - 67 x 7 produced [9,4,6,4,0,0] instead of [9,4,6,4,4,0] and rebuilt as 69. The data
    # check caught it before any training time was spent.
    out += [carry, 0]
    while len(out) < 2 * LEAD:                     # pad to the same length as the others
        out += [0, 0]
    return out


def trace_div(a, b, n):
    q = a // b
    out = [d for pair in zip(digits_lsb(q, n), [0] * n) for d in pair]
    while len(out) < 2 * LEAD:
        out += [0, 0]
    return out


TRACE_FN = {OP_ADD: trace_add, OP_SUB: trace_sub, OP_MUL: trace_mul, OP_DIV: trace_div}


def make_problem(rng, op):
    """a and b chosen so the operation is valid: a >= b for subtraction, exact for division, b is one digit for x and /."""
    if op == OP_ADD:
        a, b = int(rng.integers(0, 100)), int(rng.integers(0, 100))
    elif op == OP_SUB:
        a = int(rng.integers(0, 100)); b = int(rng.integers(0, a + 1))
    elif op == OP_MUL:
        a, b = int(rng.integers(0, 100)), int(rng.integers(1, 10))
    else:
        b = int(rng.integers(1, 10)); a = b * int(rng.integers(0, 100 // max(b, 1) + 1))
        a = min(a, 99)
    return a, b


def encode(a, b, op):
    da, db = digits_lsb(a, D), digits_lsb(b, D)
    return [da[0], da[1], op, db[0], db[1]]


def batch(probs):
    n = len(probs)
    full = np.full((n, T + 1), PAD, dtype=np.int64)
    for i, (a, b, op) in enumerate(probs):
        inp = encode(a, b, op)
        tr = TRACE_FN[op](a, b, D)
        full[i, :len(inp)] = inp
        full[i, len(inp):len(inp) + len(tr)] = tr
    x = full[:, :T]
    y = full[:, 1:T + 1].copy()
    mask_until = 4                                 # only the written trace is supervised
    m = np.zeros_like(y, dtype=bool)
    m[:, mask_until:] = True
    y[~m] = -1
    return x, y


def run_op(lm, a, b, op):
    """Apply the model once to a OP b, decoding the written trace greedily."""
    inp = encode(a, b, op)
    ctx = list(inp)
    tr = TRACE_FN[op](a, b, D)
    out = []
    for _ in range(len(tr)):
        logits, _ = lm.forward(np.array(ctx, dtype=np.int64)[None, :])
        nxt = int(np.argmax(logits[0, len(ctx) - 1, :]))
        out.append(nxt)
        ctx.append(nxt)
    return out


def rebuild(trace):
    """Read the number off a written trace: [digit][carry] pairs, digit k is the 10^k column, and the third pair carries the
    leading digit. One rule for all four operations now that all traces share a convention."""
    val = 0
    for k in range(0, min(len(trace), 2 * LEAD), 2):
        val += trace[k] * (10 ** (k // 2))
    return val


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-eval", type=int, default=500)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    t0 = time.time()
    lm = GlassLM(V, d=a.d, layers=a.layers, n_heads=a.heads, d_mlp=2 * a.d, T=T, seed=a.seed, emb_rank=4)
    print("=== can it do '2 + 2 x 4' having only learned single operations? %s ===" % time.strftime("%Y-%m-%d %H:%M:%S"))
    print("one model, four operators given as a token; it is NEVER shown two operators in one expression")
    print("model: %s parameters, context %d" % (format(lm.n_params(), ","), T))

    opt = Momentum(lm.p, lr=a.lr, momentum=0.9)
    for step in range(1, a.steps + 1):
        probs = []
        for _ in range(a.batch):
            op = int(rng.choice(OPS))
            aa, bb = make_problem(rng, op)
            probs.append((aa, bb, op))
        x, y = batch(probs)
        loss, acc, grads = lm.loss_and_grads(x, y, unk=-1)
        opt.step(grads)
        if step % 1000 == 0 or step == 1:
            print("step %5d/%d  loss %.4f  token acc %.1f%%  %.0fs" % (step, a.steps, loss, 100 * acc, time.time() - t0), flush=True)

    ev = np.random.default_rng(999)
    print()
    print("--- single operations on 500 held-out problems each ---")
    single = {}
    for op in OPS:
        ok = 0
        for _ in range(a.n_eval):
            aa, bb = make_problem(ev, op)
            tr = run_op(lm, aa, bb, op)
            want = TRACE_FN[op](aa, bb, D)
            got = rebuild(tr)
            # BUG FIXED: a dict literal evaluates ALL values, so `aa // bb` ran even for addition and crashed on b=0.
            if op == OP_ADD:
                truth = aa + bb
            elif op == OP_SUB:
                truth = aa - bb
            elif op == OP_MUL:
                truth = aa * bb
            else:
                truth = aa // bb if bb else -999
            ok += int(got == truth)
        single[op] = 100.0 * ok / a.n_eval
        print("  op %2d: %.1f%% exact" % (op, single[op]))

    print()
    print("--- COMPOSITION: a OP1 b OP2 c, two applications of the same model, never trained on these ---")
    names = {OP_ADD: "+", OP_SUB: "-", OP_MUL: "x", OP_DIV: "/"}
    ok = tot = 0
    shown = 0
    for _ in range(a.n_eval):
        # build a two-operator expression whose value fits: ((a OP1 b) OP2 c)
        op1 = int(ev.choice([OP_ADD, OP_MUL]))
        aa, bb = make_problem(ev, op1)
        mid_truth = aa + bb if op1 == OP_ADD else aa * bb
        if mid_truth < 0 or mid_truth > 99:
            continue
        op2 = int(ev.choice(OPS))
        cc, dd = make_problem(ev, op2)
        if op2 in (OP_MUL, OP_DIV):
            # BUG FIXED (2026-11-23 07:12): make_problem returns (a in 0..99, b in 1..9) for x and /, so the ONE-DIGIT operand is the
            # second value, not the first. Using cc gave a two-digit multiplier/divisor, which the model can never have seen.
            mid, other = mid_truth, dd
            if other == 0 or (op2 == OP_DIV and mid % other):
                continue
        else:
            mid, other = mid_truth, cc
        tr1 = run_op(lm, aa, bb, op1)
        mid_got = rebuild(tr1)
        if mid_got < 0 or mid_got > 99:
            tot += 1
            continue
        tr2 = run_op(lm, mid_got, other, op2)
        got = rebuild(tr2)
        if op2 == OP_ADD:
            truth = mid + other
        elif op2 == OP_SUB:
            truth = mid - other
        elif op2 == OP_MUL:
            truth = mid * other
        else:
            truth = (mid // other) if other else -999
        tot += 1
        ok += int(got == truth)
        if shown < 6:
            shown += 1
            print("  (%d %s %d) %s %d  ->  intermediate %d, final %d, expected %d  %s"
                  % (aa, names[op1], bb, names[op2], other, mid_got, got, truth, "OK" if got == truth else "WRONG"))
    comp = 100.0 * ok / max(tot, 1)
    print()
    print("RESULT single ops: " + ", ".join("%s %.1f%%" % (names[o], single[o]) for o in OPS))
    print("RESULT composition: %.1f%% exact on %d two-operator expressions" % (comp, tot))
    print("P1 every single operation >= 90%%: %s" % ("MET" if min(single.values()) >= 90 else "NOT MET"))
    print("P2 composition >= 80%%: %s" % ("MET" if comp >= 80 else "NOT MET"))
    if comp < 50:
        print("FALSIFIER FIRED: it learns four separate procedures and cannot chain them.")
        print("OUTCOME: SINGLE_OPS_ONLY")
    elif comp >= 80:
        print("FALSIFIER not fired.")
        print("OUTCOME: COMPOSES_UNSEEN_EXPRESSIONS")
    else:
        print("FALSIFIER not fired (50-80%%): it chains steps but loses accuracy on the second one.")
        print("OUTCOME: PARTIAL_COMPOSITION")
    # ---- EXPORT THE ONE MODEL THE APP WILL LOAD (2026-11-23 08:52) ----
    # One file, all four operators. The metadata tells the app what this model is: which operators it takes, where the operator token
    # sits in the input, how wide the operands are, and how many tokens the written working has. The app reads that and adapts - it is
    # not built for addition, it is built for whatever the model says it is.
        import json, base64, struct
    from lens.align import align_payload, build_manifest
    def f32(a):
        return np.ascontiguousarray(np.asarray(a, dtype=np.float32))
    outdir = os.path.join(ROOT, "app", "models")
    os.makedirs(outdir, exist_ok=True)
    tensors = {k: f32(v) for k, v in lm.p.items()}
    meta = {
        "format": "glassnet-1", "kind": "math", "task": "arithmetic with written working",
        "digits": D, "vocab": V, "context": T, "write_len": TA,
        "encode_order": ["a0", "a1", "op", "b0", "b1"],
        "op_tokens": {"add": OP_ADD, "sub": OP_SUB, "mul": OP_MUL, "div": OP_DIV},
        "op_labels": {"add": "+", "sub": "-", "mul": "x", "div": "/"},
        "trace": "digit-carry pairs, least significant first; the third pair holds the leading digit",
        "d_model": int(a.d), "layers": int(a.layers), "heads": int(a.heads),
        "d_mlp": int(2 * a.d), "emb_rank": 4, "params": int(lm.n_params()),
        "per_op_heldout": {k: round(v, 1) for k, v in single.items()},
        "composition_heldout": round(comp, 1), "seed": int(a.seed), "steps": int(a.steps),
    }
    payload = {"__meta__": meta, "tensors": {k: {"shape": list(v.shape),
               "b64": base64.b64encode(v.tobytes()).decode("ascii")} for k, v in tensors.items()}}
    path = os.path.join(outdir, "mathall.glassnet")
    payload = align_payload(payload)          # AUTOMATIC LAYER ALIGNMENT - permanent, applied at every export
    print("aligned: %d tensors across %d layers, %s parameters, no weight changed"
          % (payload["__meta__"]["alignment"]["tensor_count"], payload["__meta__"]["alignment"]["layer_count"],
             format(payload["__meta__"]["alignment"]["param_total"], ",")))
    with open(path, "w") as f:
        json.dump(payload, f)
    # safetensors alongside it, written by hand
    hdr, blobs, off = {"__metadata__": {k: str(v) for k, v in meta.items() if not isinstance(v, dict)}}, [], 0
    for name, arr in tensors.items():
        b = arr.tobytes()
        hdr[name] = {"dtype": "F32", "shape": list(arr.shape), "data_offsets": [off, off + len(b)]}
        blobs.append(b); off += len(b)
    hj = json.dumps(hdr, separators=(",", ":")).encode()
    hj += b" " * ((8 - len(hj) % 8) % 8)
    with open(os.path.join(outdir, "mathall.safetensors"), "wb") as f:
        f.write(struct.pack("<Q", len(hj))); f.write(hj)
        for b in blobs: f.write(b)
    print("exported: app/models/mathall.glassnet (%s bytes, %d tensors) + mathall.safetensors"
          % (format(os.path.getsize(path), ","), len(tensors)))
    print("COMPOSE COMPLETE")


if __name__ == "__main__":
    main()
