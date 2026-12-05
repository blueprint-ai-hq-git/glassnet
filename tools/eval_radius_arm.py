"""Score a radius arm on the four instruments, against run 9 as the matched reference.

One tool instead of three hardcoded ones (memory_init_vs_trained.py, freerun_confirm.py and state_memory.py all load scan9_ep1500.npz by name), so a new checkpoint can be
judged on exactly the same protocol:

  1. held-out teacher-forced accuracy (12 chunks, scored positions 64..127, target = next token)
  2. free-running accuracy and repetition (40 starts x 40 steps, matches tools/freerun_confirm.py)
  3. memory decay: perturb the input k steps back, measure the state's relative movement, k = 1..32
  4. Wh spectral radius, which is what the clamp controls

Run: .venv-gpu/bin/python3 -u tools/eval_radius_arm.py <ckpt.npz> [reference.npz]
"""
import os, sys, json, numpy as np
P = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
W = P + "/data/chat/prepared_mix_ctrl_honest"
words = json.load(open(W + "/vocab_v12000.json")); UNK = words.index("<unk>"); V = len(words)
ids = np.load(W + "/ids_v12000.npy", mmap_mode="r")
VAL_TOKENS = 500_000
train_hi = len(ids) - VAL_TOKENS
CHUNK, SCORE_N = 128, 64

def load(path):
    return {k: v.astype(np.float64) for k, v in np.load(path, allow_pickle=False).items() if k != "__meta__"}

def logits(p, h, last):
    s = np.sqrt(np.mean(h ** 2) + 1e-8)
    lg = ((h / s) * p["gain_ro"]) @ p["Wa"] + p["ba"]
    if "Wd" in p:
        lg = lg + np.maximum(p["emb"][last] @ p["Wd"], 0.0) @ p["emb"].T
    lg = lg.copy(); lg[UNK] = -1e9
    return lg

N_CHUNKS = int(os.environ.get("EVAL_CHUNKS", "104"))   # 12 was the old default: 768 scored positions, SE 1.47 points, which cannot resolve a 1-point difference.
                                                       # 104 chunks = 6,656 scored positions, SE 0.50, which can. See the power note below.


def heldout_acc(p, n=None):
    n = N_CHUNKS if n is None else n
    rr = np.random.default_rng(999); ok = 0; tot = 0; tl = 0.0
    for _ in range(n):
        i = int(rr.integers(train_hi, len(ids) - CHUNK - 2))
        tok = np.asarray(ids[i:i + CHUNK], dtype=np.int64)
        h = np.zeros(p["Wh"].shape[0])
        for t in range(CHUNK - 1):
            h = np.tanh(p["emb"][tok[t]] @ p["Wx"] + h @ p["Wh"] + p["b"])
            if t >= CHUNK - SCORE_N:
                lg = logits(p, h, int(tok[t]))
                y = int(tok[t + 1])
                m = lg.max(); pr = np.exp(lg - m); pr /= pr.sum()
                tl += -np.log(pr[y] + 1e-12)
                ok += int(int(lg.argmax()) == y); tot += 1
    return 100 * ok / tot, tl / tot

def freerun(p, nst=40, ctx=64, steps=40):
    base = int(len(ids) * 0.97); H = p["Wh"].shape[0]
    oks = []; reps = []
    for k in range(nst):
        s0 = base + k * 200 + (128 - ctx)
        c = np.asarray(ids[s0:s0 + ctx], dtype=np.int64)
        truth = np.asarray(ids[s0 + ctx:s0 + ctx + steps], dtype=np.int64)
        h = np.zeros(H)
        for i in c: h = np.tanh(p["emb"][i] @ p["Wx"] + h @ p["Wh"] + p["b"])
        last = int(c[-1]); ok = 0; outs = []
        for t in range(steps):
            pr = int(logits(p, h, last).argmax()); outs.append(pr)
            ok += int(pr == truth[t]); last = pr
            h = np.tanh(p["emb"][pr] @ p["Wx"] + h @ p["Wh"] + p["b"])
        oks.append(ok); reps.append(1.0 - len(set(outs)) / steps)
    return oks, reps, steps

def decay(p, n=40, ks=(1, 2, 4, 8, 16, 32)):
    rng = np.random.default_rng(7); out = {k: [] for k in ks}; H = p["Wh"].shape[0]
    start = int(len(ids) * 0.90)
    for c in range(n):
        s0 = start + c * CHUNK
        b = np.asarray(ids[s0:s0 + CHUNK], dtype=np.int64).copy()
        h = np.zeros(H); hs = []
        for i in b:
            h = np.tanh(p["emb"][i] @ p["Wx"] + h @ p["Wh"] + p["b"]); hs.append(h.copy())
        for k in ks:
            t = CHUNK - 1; perm = b.copy(); perm[t - k] = int(rng.integers(0, V))
            if perm[t - k] == b[t - k]: continue
            h1 = np.zeros(H)
            for i in perm: h1 = np.tanh(p["emb"][i] @ p["Wx"] + h1 @ p["Wh"] + p["b"])
            out[k].append(float(np.linalg.norm(h1 - hs[t]) / (np.linalg.norm(hs[t]) + 1e-12)))
    return {k: float(np.mean(v)) for k, v in out.items()}

ck = sys.argv[1]
ref = sys.argv[2] if len(sys.argv) > 2 else P + "/lens/runs/chat/scan9_ep1500.npz"
p = load(ck); q = load(ref)
print("ARM     %s" % ck)
print("REF     %s  (run 9, TARGET_RADIUS 0.9)" % ref)
for tag, m in (("ARM", p), ("REF", q)):
    sv = float(np.linalg.svd(m["Wh"], compute_uv=False)[0])
    radius = float(np.max(np.abs(np.linalg.eigvals(m["Wh"]))))
    print("%s Wh spectral radius %.4f (what the clamp holds) | largest singular value %.4f | Frobenius %.3f" % (
        tag, radius, sv, float(np.linalg.norm(m["Wh"]))))
print()
for tag, m in (("ARM", p), ("REF", q)):
    acc, loss = heldout_acc(m)
    print("%s held-out teacher-forced: acc %.2f%%  loss %.4f nats" % (tag, acc, loss))
print()
A, ra, st = freerun(p); B, rb, _ = freerun(q)
ta = sum(A); tb = sum(B); tot = len(A) * st
print("ARM free-running %d/%d = %.2f%%  repetition %.3f" % (ta, tot, 100 * ta / tot, float(np.mean(ra))))
print("REF free-running %d/%d = %.2f%%  repetition %.3f" % (tb, tot, 100 * tb / tot, float(np.mean(rb))))
d = np.array([a - b for a, b in zip(A, B)], dtype=float)
rng = np.random.default_rng(0)
bs = np.array([d[rng.integers(0, len(d), len(d))].sum() / tot * 100 for _ in range(4000)])
lo, hi = np.percentile(bs, [2.5, 97.5])
print("paired free-running difference (ARM - REF): mean %.3f tokens of %d | bootstrap 95%% CI [%+.2f, %+.2f] points" % (d.mean(), st, lo, hi))
print("PAIRED VERDICT: %s" % ("RESOLVABLE" if (lo > 0 or hi < 0) else "NOT RESOLVABLE at this sample"))
print()
da = decay(p); db = decay(q)
print("%4s %10s %10s" % ("k", "ARM", "REF"))
for k in sorted(da): print("%4d %9.3f%% %9.3f%%" % (k, 100 * da[k], 100 * db[k]))
print()
print("MEMORY GATE (k=16 above 10 percent): ARM %s (%.3f%%) | REF %s (%.3f%%)" % (
    "PASS" if 100 * da[16] > 10 else "FAIL", 100 * da[16], "PASS" if 100 * db[16] > 10 else "FAIL", 100 * db[16]))
