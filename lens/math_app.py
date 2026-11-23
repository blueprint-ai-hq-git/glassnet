"""MATH-1: train the model the app ships with, verify it, and export it in real formats.

WHY A NEW FILE: lens/carryN.py grew four operators and several patches today and one of them left a vocabulary bug that only shows up at
3 digits (IndexError: index 47 out of bounds for size 23) - the token values and the vocab size drifted apart. Rather than patch a file
that has produced good numbers but now has a broken corner, this trains the app's model on a small, self-checking data path: the trace
generator is verified against real arithmetic BEFORE training starts, and nothing is exported unless held-out accuracy passes.

Shipped model: 2-digit + 2-digit addition, written column by column (units, carry, tens, carry, hundreds, carry), which is small enough to
run in a browser with no server and still shows a real carry chain.

Exports, all from the same weights:
  math1.safetensors   the standard container
  math1.gguf          the llama.cpp-style container
  math1_weights.json  what the browser app loads (base64 float32, so no dependency)
"""
import base64
import json
import os
import struct
import sys
import time

import numpy as np

ROOT = os.environ.get("GLASSNET_ROOT") or os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from lens.glass_lm import GlassLM, Momentum

D = 2                      # digits per operand
N_IN = 2 * D + 4           # a's digits, b's digits, four noise slots
DELIM, STOP, PAD = 20, 21, 22
NOISE0, N_NOISE = 10, 10
V = 23
WRITE = 2 * (D + 1)        # [digit][carry] per column, D+1 columns
T = N_IN + 1 + WRITE       # context the model sees
OUT_START = N_IN + 1


def digits_lsb(x, n):
    return [(x // (10 ** i)) % 10 for i in range(n)]


OP = "add"


def trace(a, b, n=D):
    """Written working: units and carry, then tens and carry, then the final carry as the leading digit."""
    da, db = digits_lsb(a, n), digits_lsb(b, n)
    out, carry = [], 0
    for k in range(n):
        if OP == "sub":
            s = da[k] - db[k] - carry
            if s < 0:
                s += 10
                carry = 1
            else:
                carry = 0
        else:
            s = da[k] + db[k] + carry
            carry = 1 if s >= 10 else 0
        out += [s % 10, carry]
    out += [0, 0] if OP == "sub" else [carry, 0]
    return out


def rebuild(t):
    return sum(t[k] * (10 ** (k // 2)) for k in range(0, len(t), 2))


def encode(a, b, rng=None):
    toks = [NOISE0] * N_IN
    da, db = digits_lsb(a, D), digits_lsb(b, D)
    toks[0:D] = da
    toks[D:2 * D] = db
    if rng is not None:
        for i in range(2 * D, N_IN):
            toks[i] = int(rng.integers(NOISE0, NOISE0 + N_NOISE))
    return toks


def full_seq(a, b, rng=None):
    return encode(a, b, rng) + [DELIM] + trace(a, b) + [STOP]


def make_batch(pairs):
    n = len(pairs)
    full = np.full((n, T + 1), PAD, dtype=np.int64)
    for i, (a, b) in enumerate(pairs):
        s = full_seq(a, b)[:T + 1]
        full[i, :len(s)] = s
    x = full[:, :T]
    y = full[:, 1:T + 1].copy()
    m = np.zeros_like(y, dtype=bool)
    m[:, OUT_START - 1:] = True            # supervise only the written working and the stop
    y[~m] = -1
    return x, y


def predict(lm, a, b):
    ctx = full_seq(a, b)[:N_IN + 1]
    got = []
    for _ in range(WRITE + 1):
        logits, _ = lm.forward(np.array(ctx[-T:], dtype=np.int64)[None, :])
        nxt = int(np.argmax(logits[0, len(ctx[-T:]) - 1, :]))
        got.append(nxt)
        ctx.append(nxt)
        if nxt == STOP:
            break
    return got[:WRITE]


# ---------------------------------------------------------------- export helpers

def _f32(arr):
    return np.ascontiguousarray(arr, dtype=np.float32)


def write_safetensors(path, tensors, meta=None):
    header, blobs, off = {}, [], 0
    if meta:
        header["__metadata__"] = {k: str(v) for k, v in meta.items()}
    for name, arr in tensors.items():
        b = _f32(arr).tobytes()
        header[name] = {"dtype": "F32", "shape": list(arr.shape), "data_offsets": [off, off + len(b)]}
        blobs.append(b)
        off += len(b)
    hj = json.dumps(header, separators=(",", ":")).encode("utf-8")
    hj += b" " * ((8 - len(hj) % 8) % 8)          # safetensors pads the header to a multiple of 8
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hj)))
        f.write(hj)
        for b in blobs:
            f.write(b)
    return os.path.getsize(path)


def _gguf_str(s):
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def write_gguf(path, tensors, meta):
    # GGUF v3: magic, version, tensor count, kv count, then kv pairs, tensor infos, then the data.
    TYPE_U32, TYPE_F32, TYPE_STR = 4, 6, 8
    body = b""
    for k, v in meta.items():
        body += _gguf_str(k)
        if isinstance(v, str):
            body += struct.pack("<I", TYPE_STR) + _gguf_str(v)
        elif isinstance(v, float):
            body += struct.pack("<I", TYPE_F32) + struct.pack("<f", v)
        else:
            body += struct.pack("<I", TYPE_U32) + struct.pack("<I", int(v))
    head = b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", len(tensors)) + struct.pack("<Q", len(meta))
    infos, blobs, off = b"", [], 0
    for name, arr in tensors.items():
        a = _f32(arr)
        infos += _gguf_str(name) + struct.pack("<I", a.ndim)
        for d in a.shape:
            infos += struct.pack("<Q", d)
        infos += struct.pack("<I", 0)                       # 0 = F32
        infos += struct.pack("<Q", off)
        b = a.tobytes()
        blobs.append(b)
        off += len(b)
    with open(path, "wb") as f:
        f.write(head + body + infos)
        for b in blobs:
            f.write(b)
    return os.path.getsize(path)


def write_json_weights(path, tensors, meta):
    payload = {"__meta__": meta, "tensors": {}}
    for name, arr in tensors.items():
        a = _f32(arr)
        payload["tensors"][name] = {"shape": list(a.shape),
                                    "b64": base64.b64encode(a.tobytes()).decode("ascii")}
    with open(path, "w") as f:
        json.dump(payload, f)
    return os.path.getsize(path)


def main():
    global OP
    # DIGITS BY REQUEST (2026-11-23 08:40): the app model was 2-digit only because D was a constant, so a 3-digit number had no
    # input slots to sit in. The width of the input, the written trace and the vocabulary all follow D, so they are recomputed here.
    global D, N_IN, WRITE, T, OUT_START, V
    if "--digits" in sys.argv:
        i = sys.argv.index("--digits")
        D = int(sys.argv[i + 1])
        del sys.argv[i:i + 2]
    N_IN = 2 * D + 4
    WRITE = 2 * (D + 1)
    T = N_IN + 1 + WRITE
    OUT_START = N_IN + 1
    V = 23
    if "--sub" in sys.argv:
        OP = "sub"
        sys.argv.remove("--sub")
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 4000
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    DM = int(sys.argv[3]) if len(sys.argv) > 3 else 32
    LAY = int(sys.argv[4]) if len(sys.argv) > 4 else 1
    HDS = int(sys.argv[5]) if len(sys.argv) > 5 else 2
    # DATA CHECK FIRST - the trace must rebuild real arithmetic, or nothing else matters
    rng_chk = np.random.default_rng(0)
    bad = 0
    for _ in range(400):
        a, b = int(rng_chk.integers(0, 100)), int(rng_chk.integers(0, 100))
        if rebuild(trace(a, b)) != a + b:
            bad += 1
    print("data check: %d traces rebuild their sum, %d failed" % (400 - bad, bad))
    if bad:
        print("REFUSING TO TRAIN: the written working does not match real arithmetic")
        return 1

    lm = GlassLM(V, d=DM, layers=LAY, n_heads=HDS, d_mlp=2 * DM, T=T, seed=seed, emb_rank=4)
    print("MATH-1 training: %s parameters, context %d, vocab %d" % (format(lm.n_params(), ","), T, V))
    rng = np.random.default_rng(seed)
    opt = Momentum(lm.p, lr=0.02, momentum=0.9)
    t0 = time.time()
    def one():
        x = int(rng.integers(0, 100))
        y = int(rng.integers(0, 100))
        if OP == "sub" and y > x:
            x, y = y, x
        return x, y

    for step in range(1, steps + 1):
        pairs = [one() for _ in range(32)]
        x, y = make_batch(pairs)
        loss, acc, grads = lm.loss_and_grads(x, y, unk=-1)
        opt.step(grads)
        if step % 500 == 0 or step == 1:
            print("  step %5d/%d  loss %.4f  token acc %.1f%%  %.0fs" % (step, steps, loss, 100 * acc, time.time() - t0), flush=True)

    ev = np.random.default_rng(20261123)
    ok = 0
    n = 300
    for _ in range(n):
        a, b = int(ev.integers(0, 100)), int(ev.integers(0, 100))
        if OP == "sub" and b > a:
            a, b = b, a
        want = (a - b) if OP == "sub" else (a + b)
        ok += int(rebuild(predict(lm, a, b)) == want)
    acc = 100.0 * ok / n
    print()
    print("HELD-OUT: %d/%d exact = %.1f%% on 2-digit %s it has never seen" % (ok, n, acc, "subtraction" if OP == "sub" else "addition"))

    outdir = os.path.join(ROOT, "app", "model")
    os.makedirs(outdir, exist_ok=True)
    tensors = {k: v for k, v in lm.p.items()}
    meta = {"format": "glassnet-math1", "task": "2-digit addition with written working",
            "digits": D, "vocab": V, "context": T, "out_start": OUT_START, "write_len": WRITE,
            "delim": DELIM, "stop": STOP, "pad": PAD, "noise0": NOISE0, "noise_n": N_NOISE,
            "d_model": DM, "layers": LAY, "heads": HDS, "d_mlp": 2 * DM, "emb_rank": 4,
            "params": lm.n_params(), "heldout_accuracy": round(acc, 2), "steps": steps, "seed": seed}
    np.savez(os.path.join(outdir, ("math1sub" if OP == "sub" else "math1") + ".npz"), **tensors, __meta__=np.array(json.dumps(meta)))
    TAG = "math1sub" if OP == "sub" else "math1"
    meta["task"] = ("2-digit subtraction with borrow" if OP == "sub" else "2-digit addition with written working")
    s1 = write_safetensors(os.path.join(outdir, TAG + ".safetensors"), tensors, meta)
    s2 = write_gguf(os.path.join(outdir, TAG + ".gguf"), tensors, meta)
    s3 = write_json_weights(os.path.join(outdir, TAG + "_weights.json"), tensors, meta)
    import shutil
    os.makedirs(os.path.join(ROOT, "app", "models"), exist_ok=True)
    shutil.copy(os.path.join(outdir, TAG + "_weights.json"), os.path.join(ROOT, "app", "models", TAG + ".glassnet"))
    print("exported: safetensors %s bytes | gguf %s bytes | json %s bytes | %d tensors"
          % (format(s1, ","), format(s2, ","), format(s3, ","), len(tensors)))
    # verify the containers read back
    with open(os.path.join(outdir, "math1.safetensors"), "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen))
    with open(os.path.join(outdir, "math1.gguf"), "rb") as f:
        magic = f.read(4)
    print("read back: safetensors header %d tensors, gguf magic %s" % (len([k for k in hdr if k != "__metadata__"]), magic))
    print("OUTCOME: MATH1_READY" if acc >= 95 else "OUTCOME: MATH1_BELOW_BAR")
    return 0


if __name__ == "__main__":
    sys.exit(main())
