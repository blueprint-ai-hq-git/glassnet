"""Batched state-core training: 8x the throughput of the per-chunk trainer, same maths.

Batch 32 chunks per step (measured best), gradient clipping at 1.0, linear lr decay, unk masked out of
the prediction, held-out = the last 500k tokens of the corpus which are never trained on.
"""
import json, os, re, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from lens import scan_tiny as S
from lens.scan_direct_batched import train_step, add_readout_gain as _arg
import lens.scan_direct_batched as B
from lens.scan_batched import renorm_recurrent

IDS = "data/chat/prepared_mix_ctrl_honest/ids_v12000.npy"
VOCAB = "data/chat/prepared_mix_ctrl_honest/vocab_v12000.json"
LOG = os.environ.get("LOG", "lens/runs/SCAN-RUN10.txt")
V_BATCH = int(os.environ.get("BATCH", "32")); STEPS = int(os.environ.get("STEPS", "1500"))
D, H, CHUNK, SCORE_N = 128, 256, 128, 64
LR0, CLIP = 0.03, 1.0
TARGET_RADIUS = float(os.environ.get("TARGET_RADIUS", "0.9"))
DEC_LAMBDA = float(os.environ.get("DEC_LAMBDA", "0.5"))
READOUT_NORM = os.environ.get("READOUT_NORM", "1") == "1"
DEC_TARGET = os.environ.get("DEC_TARGET", "")
DEC_TARGET = float(DEC_TARGET) if DEC_TARGET != "" else None
VAL_TOKENS = 500_000
words = json.load(open(VOCAB)); V = len(words); UNK = words.index("<unk>") if "<unk>" in words else 0
ids = np.load(IDS, mmap_mode="r"); N = ids.shape[0]; train_hi = N - VAL_TOKENS
from lens import scan_direct as SD
p = SD.init(V, D, H, seed=0)
if READOUT_NORM:
    p = B.add_readout_gain(p)
pos = np.arange(CHUNK - SCORE_N, CHUNK)

def log(m):
    line = time.strftime("%F %T") + " | " + m
    with open(LOG, "a") as f: f.write(line + "\n")
    print(line, flush=True)

log(f"RUN10 start: V={V} D={D} H={H} params={sum(v.size for v in p.values()):,} batch={V_BATCH} "
    f"steps={STEPS} tokens/step={V_BATCH*SCORE_N} lr0={LR0} clip={CLIP}")
rng = np.random.default_rng(0); t0 = time.time(); ema = None; seen = 0
for st in range(1, STEPS + 1):
    i = int(rng.integers(0, max(1, train_hi - CHUNK * V_BATCH - 2)))
    ch = np.stack([np.asarray(ids[i + b * CHUNK: i + (b + 1) * CHUNK + 1], dtype=np.int64) for b in range(V_BATCH)])
    lr = LR0 * (1.0 - 0.9 * (st - 1) / max(1, STEPS - 1))
    loss, acc, gnorm, _ = train_step(p, ch, pos, UNK, lr, CLIP, dec_lambda=DEC_LAMBDA,
                                     readout_norm=READOUT_NORM,
                                     dec_target=DEC_TARGET)
    renorm_recurrent(p, TARGET_RADIUS)
    seen += V_BATCH * CHUNK
    ema = loss if ema is None else 0.9 * ema + 0.1 * loss
    if st % 25 == 0:
        log(f"step {st}/{STEPS} loss {loss:.4f} ema {ema:.4f} acc {acc*100:.2f}% gnorm {gnorm:.2f} lr {lr:.4f} tokens_seen {seen:,} {time.time()-t0:.0f}s")
    if st % 250 == 0:
        np.savez(f"lens/runs/chat/scan10_ep{st}.npz", **p, __meta__=json.dumps({"V": V, "D": D, "H": H, "step": st}))
        log(f"checkpoint scan10_ep{st}.npz")

def held_out(n=12):
    rr = np.random.default_rng(999); tl, ta = 0.0, []
    for _ in range(n):
        i = int(rr.integers(train_hi, N - CHUNK - 2))
        ch = np.asarray(ids[i:i + CHUNK], dtype=np.int64)[None, :]
        xs = p["emb"][ch[:, :-1]].astype(np.float64); T = xs.shape[1]
        hs = np.zeros((1, T + 1, H))
        for t in range(T): hs[:, t + 1] = np.tanh(xs[:, t] @ p["Wx"] + hs[:, t] @ p["Wh"] + p["b"])
        pos_h = np.arange(T - SCORE_N, T)          # positions that actually exist in this window
        lg = hs[:, pos_h + 1][0] @ p["Wa"] + p["ba"]; lg[:, UNK] = -1e9
        m = lg.max(axis=1, keepdims=True); z = np.exp(lg - m); pr = z / z.sum(axis=1, keepdims=True)
        tg = ch[0, 1:][pos_h]
        tl += float(-np.log(pr[np.arange(len(tg)), tg] + 1e-12).mean()); ta.append(float((pr.argmax(axis=1) == tg).mean()))
    return tl / n, float(np.mean(ta))

def talk(prompt, n=20, rep=1.15):
    stoi = {w: i for i, w in enumerate(words)}
    cur = [stoi.get(t, UNK) for t in re.findall(r"[A-Za-z']+|[0-9]+|[^\sA-Za-z0-9]", prompt.lower())]
    h = np.zeros(H); used = {}
    for i in cur: h = np.tanh(p["emb"][i].astype(np.float64) @ p["Wx"] + h @ p["Wh"] + p["b"])
    out = []
    for _ in range(n):
        lg = (h @ p["Wa"] + p["ba"]).astype(np.float64).copy(); lg[UNK] = -1e9
        for t, c in used.items(): lg[t] -= np.log(rep) * c
        nx = int(lg.argmax()); out.append(words[nx] if nx < V else "?"); used[nx] = used.get(nx, 0) + 1
        h = np.tanh(p["emb"][nx].astype(np.float64) @ p["Wx"] + h @ p["Wh"] + p["b"])
    return " ".join(out)

vl, va = held_out()
log(f"HELD-OUT loss {vl:.4f} acc {va*100:.2f}% (train ema {ema:.4f}) gap {vl-ema:+.4f}")
log("CAN IT TALK (greedy, unk masked):")
for q in ["Human: hello , how are you ?\n\nAssistant:", "Human: what is your name ?\n\nAssistant:",
          "Human: what is the capital of france ?\n\nAssistant:", "Human: tell me about the sea .\n\nAssistant:"]:
    log("  H: " + q.split(chr(10))[0].replace("Human: ", "") + "  ||  A: " + talk(q))
log("RUN10 COMPLETE")
