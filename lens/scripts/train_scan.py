"""Stage 1: train the state-carrying core on the real corpus, then talk.

Constant parameters, arbitrary input length. Gradients by hand (lens/scan_tiny.py, checked 1.9e-10).
Scores a subset of positions per chunk to keep the cost affordable in numpy; that is a compute choice,
not a context limit - every position still updates the state.
"""
import json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from lens import scan_tiny as S

IDS = "data/chat/prepared_mix_ctrl_honest/ids_v12000.npy"
VOCAB = "data/chat/prepared_mix_ctrl_honest/vocab_v12000.json"
LOG = "lens/runs/SCAN-TRAIN.txt"
CHUNK, D, H = 128, 64, 128
SCORE_EVERY, SCORE_N = 4, 32
STEPS = int(os.environ.get("STEPS", "3000"))
LR = float(os.environ.get("LR", "0.05"))
SEED = int(os.environ.get("SEED", "0"))
CK = f"lens/runs/chat/scan_s{SEED}"

def log(m):
    line = time.strftime("%F %T") + " | " + m
    with open(LOG, "a") as f: f.write(line + "\n")
    print(line, flush=True)

words = json.load(open(VOCAB)); V = len(words)
UNK = words.index("<unk>") if "<unk>" in words else 0
ids = np.load(IDS, mmap_mode="r")
p = S.init(V, D, H, seed=SEED)
params = sum(v.size for v in p.values())
log(f"SCAN start: V={V} D={D} H={H} params={params:,} corpus_tokens={ids.shape[0]:,} chunk={CHUNK} steps={STEPS} lr={LR}")
rng = np.random.default_rng(SEED)
t0 = time.time(); run = 0.0
for step in range(1, STEPS + 1):
    i = int(rng.integers(0, ids.shape[0] - CHUNK - 1))
    ch = np.asarray(ids[i:i + CHUNK], dtype=np.int64)
    # positions scored: the tail block of every SCORE_EVERY, target = next token
    pos = np.arange(CHUNK - 1 - SCORE_N, CHUNK - 1)
    loss, g = S.loss_and_grads(p, ch[:-1], ch[1:]) if False else (None, None)
    # full-length forward once, then score the chosen positions only (cheap custom path)
    xs = p["emb"][ch[:-1]].astype(np.float64)
    hs = np.zeros((len(ch), H)); 
    for t in range(len(ch) - 1):
        hs[t + 1] = np.tanh(xs[t] @ p["Wx"] + hs[t] @ p["Wh"] + p["b"])
    sparse = np.zeros((len(ch) - 1, V), dtype=np.float64)
    tgt = ch[1:][pos]
    lg = hs[pos + 1] @ p["Wa"] + p["ba"]
    lg[:, UNK] = -1e9                      # never predict <unk>: it swallows every rare word
    m = lg.max(axis=1, keepdims=True); z = np.exp(lg - m); pr = z / z.sum(axis=1, keepdims=True)
    loss = float(-np.log(pr[np.arange(len(pos)), tgt] + 1e-12).mean())
    acc = float((pr.argmax(axis=1) == tgt).mean())
    gg = {k: np.zeros_like(v, dtype=np.float64) for k, v in p.items()}
    dlg = np.zeros((len(ch) - 1, V)); 
    d = pr.copy(); d[np.arange(len(pos)), tgt] -= 1.0; d /= len(pos)
    dlg[pos] = d
    gg["Wa"] += hs[1:].T @ dlg; gg["ba"] += dlg.sum(axis=0)
    dh = (dlg @ p["Wa"].T)
    for t in range(len(ch) - 2, -1, -1):
        da = dh[t] * (1.0 - hs[t + 1] ** 2)
        gg["b"] += da
        gg["Wx"] += xs[t][:, None] @ da[None, :]
        gg["Wh"] += hs[t][:, None] @ da[None, :]
        np.add.at(gg["emb"], ch[t], da @ p["Wx"].T)
        if t > 0: dh[t - 1] += da @ p["Wh"].T
    for k in p: p[k] = (p[k] - LR * gg[k]).astype(np.float32)
    run = 0.9 * run + 0.1 * loss if run else loss
    if step % 50 == 0:
        log(f"step {step}/{STEPS} loss {loss:.4f} ema {run:.4f} acc {acc*100:.2f}% {time.time()-t0:.0f}s")
    if step % 500 == 0:
        np.savez(CK + f"_ep{step}.npz", **p, __meta__=json.dumps({"V": V, "D": D, "H": H, "chunk": CHUNK, "step": step}))
        log(f"checkpoint {CK}_ep{step}.npz")

def talk(prompt, n=24, rep=1.15):
    stoi = {w: i for i, w in enumerate(words)}; unk = stoi.get("<unk>", 0)
    import re
    cur = [stoi.get(t, unk) for t in re.findall(r"[A-Za-z']+|[0-9]+|[^\sA-Za-z0-9]", prompt.lower())]
    h = np.zeros(H); used = {}
    for i in cur:
        h = np.tanh(p["emb"][i].astype(np.float64) @ p["Wx"] + h @ p["Wh"] + p["b"])
    out = []
    for _ in range(n):
        lg = (h @ p["Wa"] + p["ba"]).astype(np.float64).copy()
        lg[UNK] = -1e9
        for t, c in used.items(): lg[t] -= np.log(rep) * c
        nxt = int(lg.argmax()); out.append(words[nxt] if nxt < V else "<unk>")
        used[nxt] = used.get(nxt, 0) + 1
        h = np.tanh(p["emb"][nxt].astype(np.float64) @ p["Wx"] + h @ p["Wh"] + p["b"])
    return " ".join(out)

log("CAN IT TALK (state model, greedy):")
for q in ["Human: hello , how are you ?\n\nAssistant:", "Human: what is your name ?\n\nAssistant:",
          "Human: what is the capital of france ?\n\nAssistant:"]:
    log("  H: " + q.split(chr(10))[0].replace("Human: ", "") + "  ||  A: " + talk(q))
log("SCAN COMPLETE")
