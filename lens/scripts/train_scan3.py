"""Run 3 of the state core: gradient clipping + lr decay + a real held-out split.

Changes vs run 2 are exactly three (docs/history/SCAN2-PREDICTIONS.md): clip the global gradient
norm at 1.0, decay the learning rate linearly to LR/10, and widen the state. Everything else -
tied vocabulary, unk masked out of the prediction, hand-written BPTT - is unchanged.
"""
import json, os, re, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from lens import scan_tiny as S

IDS = "data/chat/prepared_mix_ctrl_honest/ids_v12000.npy"
VOCAB = "data/chat/prepared_mix_ctrl_honest/vocab_v12000.json"
LOG = os.environ.get("LOG", "lens/runs/SCAN-RUN3.txt")
D, H = int(os.environ.get("D", "128")), int(os.environ.get("H", "256"))
CHUNK, SCORE_N = 128, 64
STEPS = int(os.environ.get("STEPS", "20000"))
LR0 = float(os.environ.get("LR", "0.03"))
CLIP = float(os.environ.get("CLIP", "1.0"))
SEED = int(os.environ.get("SEED", "0"))
VAL_TOKENS = 500_000
CK = f"lens/runs/chat/scan3_s{SEED}"

def log(m):
    line = time.strftime("%F %T") + " | " + m
    with open(LOG, "a") as f: f.write(line + "\n")
    print(line, flush=True)

words = json.load(open(VOCAB)); V = len(words)
UNK = words.index("<unk>") if "<unk>" in words else 0
ids = np.load(IDS, mmap_mode="r")
N = ids.shape[0]
train_hi = N - VAL_TOKENS
p = S.init(V, D, H, seed=SEED)
params = sum(v.size for v in p.values())
log(f"RUN3 start: V={V} D={D} H={H} params={params:,} train_tokens={train_hi:,} held_out={VAL_TOKENS:,} "
    f"chunk={CHUNK} scored={SCORE_N} steps={STEPS} lr0={LR0} clip={CLIP}")
rng = np.random.default_rng(SEED)

def step(ch, lr):
    """one chunk: forward, masked-softmax loss on the last SCORE_N positions, BPTT with clipping"""
    xs = p["emb"][ch[:-1]].astype(np.float64)
    T = len(xs)
    hs = np.zeros((T + 1, H))
    for t in range(T):
        hs[t + 1] = np.tanh(xs[t] @ p["Wx"] + hs[t] @ p["Wh"] + p["b"])
    pos = np.arange(T - SCORE_N, T)
    lg = hs[pos + 1] @ p["Wa"] + p["ba"]
    lg[:, UNK] = -1e9
    m = lg.max(axis=1, keepdims=True); z = np.exp(lg - m); pr = z / z.sum(axis=1, keepdims=True)
    tgt = ch[1:][pos]
    loss = float(-np.log(pr[np.arange(len(pos)), tgt] + 1e-12).mean())
    acc = float((pr.argmax(axis=1) == tgt).mean())
    g = {k: np.zeros_like(v, dtype=np.float64) for k, v in p.items()}
    dlg = np.zeros((T, V))
    d = pr.copy(); d[np.arange(len(pos)), tgt] -= 1.0; d /= len(pos)
    dlg[pos] = d
    g["Wa"] += hs[1:].T @ dlg; g["ba"] += dlg.sum(axis=0)
    dh = dlg @ p["Wa"].T
    for t in range(T - 1, -1, -1):
        da = dh[t] * (1.0 - hs[t + 1] ** 2)
        g["b"] += da
        g["Wx"] += xs[t][:, None] @ da[None, :]
        g["Wh"] += hs[t][:, None] @ da[None, :]
        np.add.at(g["emb"], ch[t], da @ p["Wx"].T)
        if t > 0: dh[t - 1] += da @ p["Wh"].T
    norm = float(np.sqrt(sum((v ** 2).sum() for v in g.values())))
    scale = min(1.0, CLIP / (norm + 1e-12))
    for k in p: p[k] = (p[k] - lr * scale * g[k]).astype(np.float32)
    return loss, acc, norm, scale

t0 = time.time(); ema = None
for st in range(1, STEPS + 1):
    i = int(rng.integers(0, train_hi - CHUNK - 2))
    ch = np.asarray(ids[i:i + CHUNK], dtype=np.int64)
    lr = LR0 * (1.0 - 0.9 * (st - 1) / max(1, STEPS - 1))       # linear decay to LR/10
    loss, acc, norm, scale = step(ch, lr)
    ema = loss if ema is None else 0.9 * ema + 0.1 * loss
    if st % 100 == 0:
        log(f"step {st}/{STEPS} loss {loss:.4f} ema {ema:.4f} acc {acc*100:.2f}% gnorm {norm:.2f} "
            f"clipx{scale:.2f} lr {lr:.4f} {time.time()-t0:.0f}s")
    if st % 1000 == 0:
        np.savez(CK + f"_ep{st}.npz", **p, __meta__=json.dumps({"V": V, "D": D, "H": H, "step": st}))
        log(f"checkpoint {CK}_ep{st}.npz")

def held_out(n_chunks=20):
    lo, hi = train_hi, N - CHUNK - 2
    tot, accs = 0.0, []
    rr = np.random.default_rng(999)
    for _ in range(n_chunks):
        i = int(rr.integers(lo, hi))
        ch = np.asarray(ids[i:i + CHUNK], dtype=np.int64)
        xs = p["emb"][ch[:-1]].astype(np.float64); T = len(xs)
        hs = np.zeros((T + 1, H))
        for t in range(T):
            hs[t + 1] = np.tanh(xs[t] @ p["Wx"] + hs[t] @ p["Wh"] + p["b"])
        pos = np.arange(T - SCORE_N, T)
        lg = hs[pos + 1] @ p["Wa"] + p["ba"]; lg[:, UNK] = -1e9
        m = lg.max(axis=1, keepdims=True); z = np.exp(lg - m); pr = z / z.sum(axis=1, keepdims=True)
        tgt = ch[1:][pos]
        tot += float(-np.log(pr[np.arange(len(pos)), tgt] + 1e-12).mean())
        accs.append(float((pr.argmax(axis=1) == tgt).mean()))
    return tot / n_chunks, float(np.mean(accs))

def talk(prompt, n=20, rep=1.15):
    stoi = {w: i for i, w in enumerate(words)}
    cur = [stoi.get(t, UNK) for t in re.findall(r"[A-Za-z']+|[0-9]+|[^\sA-Za-z0-9]", prompt.lower())]
    h = np.zeros(H); used = {}
    for i in cur:
        h = np.tanh(p["emb"][i].astype(np.float64) @ p["Wx"] + h @ p["Wh"] + p["b"])
    out = []
    for _ in range(n):
        lg = (h @ p["Wa"] + p["ba"]).astype(np.float64).copy(); lg[UNK] = -1e9
        for t, c in used.items(): lg[t] -= np.log(rep) * c
        nx = int(lg.argmax()); out.append(words[nx] if nx < V else "?"); used[nx] = used.get(nx, 0) + 1
        h = np.tanh(p["emb"][nx].astype(np.float64) @ p["Wx"] + h @ p["Wh"] + p["b"])
    return " ".join(out)

vl, va = held_out()
log(f"HELD-OUT loss {vl:.4f} acc {va*100:.2f}%  (train ema {ema:.4f})  gap {vl-ema:+.4f}")
log("CAN IT TALK (greedy, unk masked):")
for q in ["Human: hello , how are you ?\n\nAssistant:", "Human: what is your name ?\n\nAssistant:",
          "Human: what is the capital of france ?\n\nAssistant:", "Human: tell me about the sea .\n\nAssistant:",
          "Human: how do i learn to code ?\n\nAssistant:"]:
    log("  H: " + q.split(chr(10))[0].replace("Human: ", "") + "  ||  A: " + talk(q))
log("RUN3 COMPLETE")
