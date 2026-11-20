"""Train the two-layer model with a per-layer readout, and report BOTH layers' accuracy.

The transparency deliverable for FLAW 2: layer 1 has its own readout trained on the same next-token objective, so it produces a
statement of its own. This driver prints layer 1's accuracy beside layer 2's, so the claim "each layer is meaningful" is a number
rather than a diagram.
"""
import json, os, sys, time
import numpy as np

P = "/run/media/yahya/HARD DISK 4/GlassNet"
sys.path.insert(0, P)
import lens.tokmem as TM
import lens.model2 as M2

W = P + "/data/chat/prepared_mix_ctrl_honest"
ids = np.load(W + "/ids_v12000.npy", mmap_mode="r")
words = json.load(open(W + "/vocab_v12000.json"))
V = len(words); UNK = words.index("<unk>") if "<unk>" in words else 0
N = len(ids); train_hi = N - 500_000
D = int(os.environ.get("D", "128")); H = int(os.environ.get("H", "256"))
STEPS = int(os.environ.get("STEPS", "1200")); BATCH = int(os.environ.get("BATCH", "16"))
CHUNK, SCORE = 128, 64
LR0 = float(os.environ.get("LR0", "0.03")); CLIP = float(os.environ.get("CLIP", "1.0"))
AUX_W = float(os.environ.get("AUX_W", "0.3"))
SEED = int(os.environ.get("SEED", "0")); CK_PREFIX = os.environ.get("CK_PREFIX", "depth2")
LOG = os.environ.get("LOG", "lens/runs/DEPTH2.txt"); EVAL_CHUNKS = int(os.environ.get("EVAL_CHUNKS", "104"))


def log(m):
    line = time.strftime("%F %T") + " | " + m
    with open(LOG, "a") as f:
        f.write(line + "\n")
    print(line, flush=True)


p = {k: v.astype(np.float64) for k, v in M2.init_model2(V, D, H, seed=SEED).items()}
bank = {}
pos = np.arange(CHUNK - SCORE, CHUNK)
rng = np.random.default_rng(SEED)
log("RUN start: prefix=%s layers=2 D=%d H=%d params=%s batch=%d steps=%d aux_w=%s"
    % (CK_PREFIX, D, H, format(sum(v.size for v in p.values()), ","), BATCH, STEPS, AUX_W))

ema = None; t0 = time.time()
for st in range(1, STEPS + 1):
    i = int(rng.integers(0, max(1, train_hi - CHUNK * BATCH - 2)))
    ch = np.stack([np.asarray(ids[i + b * CHUNK: i + (b + 1) * CHUNK + 1], dtype=np.int64) for b in range(BATCH)])
    lr = LR0 * (1.0 - 0.9 * (st - 1) / max(1, STEPS - 1))
    loss, acc, (g, gbank), _, raw = M2.forward_backward2(p, bank, ch, pos, UNK, 0, aux_w=AUX_W, clip=CLIP)
    norm = float(np.sqrt(sum((v ** 2).sum() for v in g.values())))
    s = min(1.0, CLIP / (norm + 1e-12))
    for k in p:
        p[k] = (p[k] - lr * s * g[k]).astype(np.float32)
    ema = loss if ema is None else 0.9 * ema + 0.1 * loss
    if st % 25 == 0:
        log("step %d/%d loss %.4f ema %.4f acc2 %.2f%% acc1 %.2f%% gnorm %.2f lr %.4f %ds"
            % (st, STEPS, loss, ema, acc * 100, (M2.LAST_ACC1 or 0) * 100, raw, lr, time.time() - t0))
    if st % 250 == 0 or st == STEPS:
        ck = f"lens/runs/chat/{CK_PREFIX}_ep{st}.npz"
        np.savez(ck, **p, __meta__=json.dumps({"step": st, "D": D, "H": H, "V": V, "seed": SEED,
                                               "rng_state": rng.bit_generator.state, "ema": float(ema)}))
        log("checkpoint %s" % ck)


def held_out(n=EVAL_CHUNKS):
    rr = np.random.default_rng(999); tot = 0.0; a2 = []; a1 = []
    for _ in range(n):
        i = int(rr.integers(train_hi, N - CHUNK - 2))
        ch = np.asarray(ids[i:i + CHUNK + 1], dtype=np.int64)[None, :]
        l, a, _, _, _ = M2.forward_backward2(p, bank, ch, pos, UNK, 0, aux_w=AUX_W, want_grads=False)
        tot += l; a2.append(a); a1.append(M2.LAST_ACC1 or 0.0)
    return tot / n, float(np.mean(a2)), float(np.mean(a1))


vl, va2, va1 = held_out()
log("HELD-OUT loss %.4f acc2 %.2f%% acc1 %.2f%% (train ema %.4f)" % (vl, va2 * 100, va1 * 100, ema))
log("PER-LAYER: layer 2 (the answer) %.2f%% | layer 1 (its own readout) %.2f%%" % (va2 * 100, va1 * 100))
log("%s COMPLETE" % CK_PREFIX)
