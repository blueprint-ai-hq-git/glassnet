"""Training loop for the warm-start arm: shipped model + one certified block, trained end to end in NumPy.

Pilot mode exists because the honest question before an arm is not "can it train" but "how fast does it train". The loop prints per-step timing so the decision to
move to GPU is made on a measurement instead of an assumption.

Loss is the same next-token cross entropy as every other arm this week, on the same held-out split, with the same window size. Nothing about the measurement
protocol is relaxed for the new architecture.
"""
import sys, os, json, time, argparse, numpy as np
sys.path.insert(0, "/run/media/yahya/HARD DISK 4/GlassNet")
from lens import block as B

P = "/run/media/yahya/HARD DISK 4/GlassNet"
D = P + "/data/chat/prepared_mix_ctrl_honest"
CK = P + "/lens/runs/chat/warmstart_block1_d1024.npz"

ap = argparse.ArgumentParser()
ap.add_argument("--steps", type=int, default=40)
ap.add_argument("--batch", type=int, default=4)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--clip", type=float, default=1.0,
                help="per-group gradient-norm clip. Measured cause of the first divergence: Wo and Wd start at exactly zero, so their gradient is a large "
                     "outer product (norms 2.4e3 and 2.8e3 against 4-71 for every other group) and a single unclipped lr of 0.01 exploded them. Clipping each "
                     "group to the same norm makes one learning rate meaningful again.")
ap.add_argument("--out", default="lens/runs/WARMSTART-PILOT.txt")
ap.add_argument("--passes", type=int, default=0,
                help="epoch mode. Walk DISTINCT windows in a fresh shuffle each pass instead of sampling with replacement, and evaluate + checkpoint once "
                     "per pass. Pre-registered reason (docs/history/WARMSTART-MEMORISES.md): 120 steps of replacement sampling gave train -2.13 nats and "
                     "held-out +0.008, a data-and-batching signature. This mode tests that directly.")
ap.add_argument("--pass-windows", type=int, default=2000, help="distinct windows per pass (CPU cost is ~149 windows/minute)")
ap.add_argument("--tag", default="run",
                help="prefix for per-pass checkpoints. REQUIRED in practice: an untagged run restarted at pass 1 and silently overwrote the original "
                     "warmstart_pass1.npz, because the pass index restarts on resume. Caught in smoke testing 11:15.")
ap.add_argument("--resume", default=None, help="checkpoint to continue from, e.g. lens/runs/chat/warmstart_pass2.npz")
ap.add_argument("--paired-eval", action="store_true",
                help="evaluate PAIRED over 200 held-out windows with a bootstrap interval. Standing rule from docs/history/PAIRED-RESOLUTION.md: "
                     "pairing removes a factor of 29 of the noise because window difficulty is shared by both models.")
ap.add_argument("--eval-every", type=int, default=0, help="print held-out loss every N steps; 0 = only at the end")
a = ap.parse_args()

z = np.load(CK, allow_pickle=True)
meta = json.loads(str(z["__meta__"]))
Pm = {k: z[k].astype(np.float32) for k in z.files if k != "__meta__"}
blk = {k.replace("block.", ""): Pm[k] for k in list(Pm) if k.startswith("block.")}
blk["_d"], blk["_h"], blk["_g"] = meta["d"], meta["heads"], meta["kv_heads"]
blk["_dh"], blk["_ff"] = meta["d"] // meta["heads"], meta["ff"]
blk["alpha"] = np.float32(meta["alpha"])
emb, cW, cb, aW, ab = Pm["emb"], Pm["concept.W"], Pm["concept.b"], Pm["answer.W"], Pm["answer.b"]
V, Dm = emb.shape
W = meta["window"]
print("loaded: V=%d D=%d W=%d K=%d | block heads %d/%d | alpha %.1f" % (V, Dm, W, cW.shape[1], blk["_h"], blk["_g"], blk["alpha"]))

ids = np.load(D + "/ids_v12000.npy", mmap_mode="r")
bounds = np.load(D + "/bounds_v12000.npy", mmap_mode="r")
split = np.load(D + "/split_matched_v1.npy", mmap_mode="r")
def windows(split_val, n):
    out = []
    for j in range(len(bounds) - 1):
        if int(split[j]) != split_val:
            continue
        b0, b1 = int(bounds[j]), int(bounds[j + 1])
        for s in range(b0, b1 - W - 1, W):
            out.append(s)
            if len(out) >= n:
                return np.array(out)
    return np.array(out)

rng = np.random.default_rng(0)
tr_s = windows(0, 4000)
va_s = windows(1, 200)
print("train windows %d | val windows %d" % (len(tr_s), len(va_s)))

PARAMS = ["emb", "concept.W", "concept.b", "answer.W", "answer.b"] + ["block." + k for k in ("n1", "Wq", "Wk", "Wv", "Wo", "n2", "Wg", "Wu", "Wd", "g3")]
def param(name):
    return Pm[name]

def forward_window(start):
    win = np.asarray(ids[start:start + W], dtype=np.int64)
    tgt = int(ids[start + W])
    x = emb[win]
    y, cache = B.forward(blk, x, np.arange(W, dtype=np.float32))
    flat = y.reshape(W * Dm)
    h = 1.0 / (1.0 + np.exp(-(flat @ cW + cb)))
    logits = h @ aW + ab
    m = logits.max()
    lse = m + np.log(np.exp(logits - m).sum())
    loss = lse - logits[tgt]
    return loss, (win, cache, flat, h, logits, lse, tgt)

def backward_window(cachepack):
    win, cache, flat, h, logits, lse, tgt = cachepack
    gl = np.exp(logits - lse)
    gl[tgt] -= 1.0
    grads = {}
    grads["answer.W"] = np.outer(h, gl); grads["answer.b"] = gl.copy()
    dh = aW @ gl
    dz = dh * h * (1.0 - h)
    grads["concept.W"] = np.outer(flat, dz); grads["concept.b"] = dz.copy()
    dflat = (cW @ dz).reshape(W, Dm)
    dx, gb = B.backward(blk, cache, dflat)
    for k, v in gb.items():
        grads["block." + k] = v
    gemb = np.zeros_like(emb)
    np.add.at(gemb, win, dx)
    grads["emb"] = gemb
    return grads

def evaluate(n=40):
    tot = 0.0
    for s in va_s[:n]:
        l, _ = forward_window(s)
        tot += l
    return tot / min(n, len(va_s))

t0 = time.time()
if a.resume:
    rz = np.load(a.resume, allow_pickle=True)
    for k in PARAMS:
        if k in rz.files:
            Pm[k][...] = rz[k]
    print("RESUMED from %s" % a.resume, flush=True)

if a.paired_eval:
    pe_s = windows(1, 200)
    def ship_loss(start):
        win = np.asarray(ids[start:start + W], dtype=np.int64); tgt = int(ids[start + W])
        # the shipped baseline BYPASSES the block entirely: that is the model this arm started from, and it is the correct paired reference
        y = emb[win]
        flat = y.reshape(1, W * Dm)
        h = 1.0 / (1.0 + np.exp(-(flat @ cW + cb)))
        lg = (h @ aW + ab)[0]
        m = lg.max()
        return (m + np.log(np.exp(lg - m).sum())) - lg[tgt]
    def arm_loss(start):
        win = np.asarray(ids[start:start + W], dtype=np.int64); tgt = int(ids[start + W])
        y, _ = B.forward(blk, emb[win], np.arange(W, dtype=np.float32))
        flat = y.reshape(1, W * Dm)
        h = 1.0 / (1.0 + np.exp(-(flat @ cW + cb)))
        lg = (h @ aW + ab)[0]
        m = lg.max()
        return (m + np.log(np.exp(lg - m).sum())) - lg[tgt]
    BASE = np.array([ship_loss(s) for s in pe_s])
    print("PAIRED BASELINE over %d held-out windows: mean %.4f nats" % (len(BASE), BASE.mean()), flush=True)
    def paired_report(tag):
        arm = np.array([arm_loss(s) for s in pe_s])
        d = arm - BASE
        bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)])
        lo, hi = np.percentile(bs, [2.5, 97.5])
        print("  %s paired %+.5f nats  CI [%+.5f, %+.5f]  -> %s" % (
            tag, d.mean(), lo, hi, "RESOLVABLE" if (lo > 0 or hi < 0) else "not resolvable"), flush=True)
        return d.mean()
    paired_report("at resume")

if a.passes:
    print("EPOCH MODE: %d passes x %d distinct windows, batch %d, lr %.4f, clip %.2f" % (a.passes, a.pass_windows, a.batch, a.lr, a.clip))
    print("BASELINE (this run's protocol): val %.4f nats over 40 held-out windows" % evaluate(40), flush=True)
    base_val = evaluate(40)
    for ps in range(a.passes):
        order = rng.permutation(len(tr_s))[:a.pass_windows]
        pt0 = time.time()
        run_loss, nb = 0.0, 0
        for bi in range(0, len(order), a.batch):
            chunk = order[bi:bi + a.batch]
            acc = {k: np.zeros_like(Pm[k]) for k in PARAMS}
            bl = 0.0
            for i in chunk:
                loss, cp = forward_window(tr_s[i])
                bl += loss
                g = backward_window(cp)
                for k in PARAMS:
                    acc[k] += g[k]
            for k in PARAMS:
                g = acc[k] / len(chunk)
                n = float(np.linalg.norm(g))
                if a.clip > 0 and n > a.clip:
                    g = g * (a.clip / n)
                Pm[k] -= a.lr * g.astype(np.float32)
            run_loss += bl; nb += len(chunk)
        v = evaluate(40)
        print("PASS %d/%d  train %.4f  VAL40 %.4f  (%.1f min)" % (
            ps + 1, a.passes, run_loss / nb, v, (time.time() - pt0) / 60), flush=True)
        if a.paired_eval:
            paired_report("pass %d" % (ps + 1))
        ck = "lens/runs/chat/warmstart_%s_pass%d.npz" % (a.tag, ps + 1)
        if os.path.exists(ck):
            print("  REFUSING to overwrite existing checkpoint %s - results are never destroyed" % ck, flush=True)
        else:
            np.savez(ck, **{k: Pm[k] for k in PARAMS})
            print("  checkpoint %s" % ck, flush=True)
    print()
    d_ = v - base_val
    if d_ < -0.005:
        verdict = "held-out IMPROVED by %.4f nats, past the pre-registered threshold: the block is doing work" % -d_
    elif d_ < 0:
        verdict = ("held-out improved by only %.4f nats, which is BELOW the pre-registered 0.005 threshold: directionally positive, "
                   "insufficient to claim the block works, and too small to resolve at 40 held-out windows" % -d_)
    elif d_ > 0:
        verdict = "held-out got WORSE by %.4f nats: the extra capacity is damaging generalisation" % d_
    else:
        verdict = "held-out unchanged"
    print("VERDICT: baseline %.4f -> final %.4f nats (%+.4f). %s" % (base_val, v, d_, verdict))
    if a.paired_eval:
        print("  NOTE: the line above is the UNPAIRED 40-window reading and must not be quoted as the arm's result. The arm's result is the paired "
              "200-window number from the PAIRED lines; the two differ because pairing removes a factor of ~29 of the noise.")
    raise SystemExit(0)
first_train = None
hist_val = []
hist = []
for step in range(a.steps):
    idx = rng.integers(0, len(tr_s), size=a.batch)
    acc = {k: np.zeros_like(Pm[k]) for k in PARAMS}
    bl = 0.0
    for i in idx:
        loss, cp = forward_window(tr_s[i])
        bl += loss
        g = backward_window(cp)
        for k in PARAMS:
            acc[k] += g[k]
    clipped = {}
    for k in PARAMS:
        g = acc[k] / a.batch
        n = float(np.linalg.norm(g))
        if a.clip > 0 and n > a.clip:
            g = g * (a.clip / n)
        clipped[k] = n
        Pm[k] -= a.lr * g.astype(np.float32)
    bl /= a.batch
    hist.append(bl)
    if step == 0:
        first_train = bl
    if a.eval_every and step > 0 and step % a.eval_every == 0:
        v = evaluate(40)
        print("  step %3d  train %.4f  VAL %.4f" % (step, bl, v))
        hist_val.append((step, v))
    if step % 10 == 0 or step == a.steps - 1:
        print("  step %3d  train loss %.4f  (%.2f s/step)  |g| Wo %.1f Wd %.1f emb %.1f" % (
            step, bl, (time.time() - t0) / (step + 1), clipped.get("block.Wo", 0), clipped.get("block.Wd", 0), clipped.get("emb", 0)))
val = evaluate()
print()
print("RESULT train loss first step %.4f -> last step %.4f" % (first_train, hist[-1]))
print("RESULT val loss %.4f (mean over 40 held-out windows)" % val)
print("RESULT speed %.2f s/step at batch %d -> %.1f windows/minute" % ((time.time() - t0) / a.steps, a.batch, 60 * a.batch * a.steps / (time.time() - t0)))
open(a.out, "w").write("pilot: steps %d batch %d lr %.3f clip %.2f\nfirst train loss %.4f\nlast train loss %.4f\nval loss %.4f\nval curve %s\ns/step %.2f\n" % (
    a.steps, a.batch, a.lr, a.clip, first_train, hist[-1], val, hist_val, (time.time() - t0) / a.steps))
print("wrote", a.out)
