"""REPLAY APPLIED TO THE REAL OLD MODEL, not to a toy. Fine-tune direct1024_d512 with and without rehearsal.

The old model: d=1024, 36 named concepts, direct route, tied embeddings, 47.5M parameters, scored by me at 12.15% held-out
accuracy and 6.7667 nats/token (lens/runs/OLD-MODEL-RESCORED.json). The ablation on a small copy of the SAME architecture showed
replay adds 0.93 accuracy points at three sigma (lens/runs/BRAIN-ABLATION.json). This asks whether that survives on the real
model, which is the only version that matters.

ARMS (identical starting weights, identical data stream, identical budget, seeds differ only in sampling order):
  no_replay   continue training on fresh windows only
  replay      continue training with 50% of every batch drawn from a 4,096-window reservoir

MEASUREMENT: held-out next-token accuracy and loss BEFORE and AFTER, on 4,000 windows taken from tokens the model never trained
on. VRAM is watched because this model is 30x larger than the ablation copy.

PREDICTION, WRITTEN BEFORE RUNNING: relative to the no-replay arm, replay keeps a higher FINAL accuracy - the reservoir stops the
model drifting onto the newest windows, which is the same effect the ablation measured. Expect a gap of at least 0.5 points at this
budget; if it is under 0.2 the effect does not transfer from the small copy and must be reported as not transferring.
"""
import json
import os
import time

import numpy as np

try:
    import cupy as xp
    BACKEND = "cupy"
except Exception:
    xp = np
    BACKEND = "numpy"

P = "/run/media/yahya/HARD DISK 4/GlassNet"
SHIP = P + "/lens/runs/chat/direct1024_d512_s0_best.npz"
IDS = P + "/data/chat/prepared_mix_ctrl_honest/ids_v12000.npy"
STEPS = int(os.environ.get("OLD_STEPS", "600"))
LR = float(os.environ.get("OLD_LR", "1e-4"))
BATCH = int(os.environ.get("OLD_BATCH", "16"))
REPLAY_FRAC = 0.5
REPLAY_SIZE = 4096
SEEDS = [int(x) for x in os.environ.get("OLD_SEEDS", "1").split(",")]


def load_ship():
    z = np.load(SHIP, allow_pickle=True)
    meta = json.loads(str(z["__meta__"]))
    cfg = {"V": int(meta.get("V", 12002)), "D": int(meta.get("D", 1024)), "W": int(meta.get("W", 32)),
           "C": int(z["concept.W"].shape[1])}
    w = {"emb": z["emb"].astype(np.float32), "cW": z["concept.W"].astype(np.float32),
         "cb": z["concept.b"].astype(np.float32), "aW": z["answer.W"].astype(np.float32),
         "ab": z["answer.b"].astype(np.float32), "dmix": z["dmix"].astype(np.float32)}
    return cfg, w


class OldModel:
    def __init__(self, cfg, w):
        self.cfg = cfg
        self.p = {k: xp.asarray(v) for k, v in w.items()}
        self.W, self.D, self.V, self.C = cfg["W"], cfg["D"], cfg["V"], cfg["C"]

    def forward(self, x):
        B = x.shape[0]
        flat = self.p["emb"][x].reshape(B, self.W * self.D)
        c = 1.0 / (1.0 + xp.exp(-(flat @ self.p["cW"] + self.p["cb"])))
        logits = c @ self.p["aW"] + self.p["ab"]
        pre = flat @ self.p["dmix"]
        logits = logits + xp.maximum(pre, 0) @ self.p["emb"].T
        return logits, (x, flat, c, pre)

    def step(self, x, y, lr):
        B = x.shape[0]
        logits, (x_, flat, c, pre) = self.forward(x)
        z = logits - logits.max(axis=1, keepdims=True)
        ex = xp.exp(z)
        prob = ex / ex.sum(axis=1, keepdims=True)
        ce = float(-xp.log(prob[xp.arange(B), y] + 1e-12).mean())
        dl = prob.copy()
        dl[xp.arange(B), y] -= 1.0
        dl /= B
        g = {}
        g["aW"] = c.T @ dl
        g["ab"] = dl.sum(axis=0)
        dz = (dl @ self.p["aW"].T) * c * (1 - c)
        g["cW"] = flat.T @ dz
        g["cb"] = dz.sum(axis=0)
        dpre = (dl @ self.p["emb"]) * (pre > 0)
        g["dmix"] = flat.T @ dpre
        g_emb_out = (xp.maximum(pre, 0).T @ dl).T
        dflat = dz @ self.p["cW"].T + dpre @ self.p["dmix"].T
        dE = xp.zeros_like(self.p["emb"])
        xp.add.at(dE, x, dflat.reshape(B, self.W, self.D))
        g["emb"] = dE + g_emb_out
        for k in self.p:
            self.p[k] = self.p[k] - lr * g[k]
        return ce

    def evaluate(self, wins, ys):
        tot, n, top1 = 0.0, 0, 0
        for i in range(0, len(wins), 100):
            x = xp.asarray(np.asarray(wins[i:i + 100], dtype=np.int64))
            yy = np.asarray(ys[i:i + 100], dtype=np.int64)
            logits, _ = self.forward(x)
            L = np.asarray(logits.get() if hasattr(logits, "get") else logits)
            L = L - L.max(axis=1, keepdims=True)
            pr = np.exp(L); pr /= pr.sum(axis=1, keepdims=True)
            tot += float(-np.log(pr[np.arange(len(yy)), yy] + 1e-12).mean()) * len(yy)
            top1 += int((L.argmax(axis=1) == yy).sum())
            n += len(yy)
        return tot / n, top1 / n


def data(V, W):
    POOL = int(os.environ.get("OLD_POOL", "400000"))
    ids = np.asarray(np.load(IDS, mmap_mode="r")[:POOL if POOL > 0 else None], dtype=np.int64)
    ids = np.where(ids < V, ids, 1)
    he = ids[int(len(ids) * 0.9):]
    tr = ids[:int(len(ids) * 0.9)]
    rng = np.random.default_rng(9)
    ts = rng.integers(0, len(tr) - W - 2, size=int(os.environ.get("OLD_TRAINW", "6000")))
    wins = np.stack([tr[s:s + W] for s in ts]).astype(np.int32); ys = np.array([tr[s + W] for s in ts], dtype=np.int32)
    # CANONICAL HELD-OUT SET: drawn once from its OWN generator and cached, so every run in every arm is scored on the
    # same 4,000 windows. Before this, the training draw consumed the shared generator first, so a run with a different
    # number of training windows got different held-out windows and its loss was not comparable to any other run.
    cache = P + "/lens/runs/OLD-HELDOUT-CANONICAL.npz"
    nheld = int(os.environ.get("OLD_HELDW", "4000"))
    if os.path.exists(cache):
        z = np.load(cache)
        hw, hy = z["hw"], z["hy"]
        print("held-out: CANONICAL cached set, %d windows (identical for every arm and every run)" % len(hw))
    else:
        hrng = np.random.default_rng(20261126)
        hs = hrng.integers(0, len(he) - W - 2, size=nheld)
        hw = np.stack([he[s:s + W] for s in hs]).astype(np.int32); hy = np.array([he[s + W] for s in hs], dtype=np.int32)
        np.savez_compressed(cache, hw=hw, hy=hy)
        print("held-out: created the CANONICAL cached set, %d windows, saved to lens/runs/OLD-HELDOUT-CANONICAL.npz" % len(hw))
    return wins, ys, hw, hy


def main():
    print("=== REPLAY ON THE REAL 47.5M MODEL %s ===" % time.strftime("%Y-%m-%d %H:%M:%S"))
    cfg, w = load_ship()
    print("ship: V=%d D=%d W=%d concepts=%d | steps=%d lr=%s batch=%d seeds=%s"
          % (cfg["V"], cfg["D"], cfg["W"], cfg["C"], STEPS, LR, BATCH, SEEDS))
    wins, ys, hw, hy = data(cfg["V"], cfg["W"])
    print("data: %d train windows, %d held-out" % (len(wins), len(hw)))
    net = OldModel(cfg, w)
    base_nats, base_acc = net.evaluate(hw, hy)
    print("BEFORE: held-out %.4f nats | accuracy %.2f%%   (my earlier independent score: 6.7667 / 12.15%%)"
          % (base_nats, 100 * base_acc), flush=True)
    print()
    out = {"before": {"nats": base_nats, "acc": base_acc}, "arms": {}}
    arms = [False] if os.environ.get("OLD_ARMS", "both") == "plain" else [False, True]
    for use_replay in arms:
        for sd in SEEDS:
            net = OldModel(cfg, w)                       # identical starting weights every time
            rng = np.random.default_rng(sd)
            reservoir = []
            n = len(wins)
            order = rng.permutation(n); pos = 0
            t0 = time.time()
            for s in range(STEPS):
                if use_replay:
                    nb = int(BATCH * (1 - REPLAY_FRAC))
                    if pos + nb > n:
                        order = rng.permutation(n); pos = 0
                    fresh = order[pos:pos + nb]; pos += nb
                    sel = fresh
                    if reservoir:
                        rid = rng.choice(len(reservoir), size=BATCH - nb, replace=False)
                        sel = np.concatenate([fresh, np.array([reservoir[i] for i in rid])])
                    reservoir.extend(fresh.tolist())
                    if len(reservoir) > REPLAY_SIZE:
                        reservoir = reservoir[-REPLAY_SIZE:]
                else:
                    if pos + BATCH > n:
                        order = rng.permutation(n); pos = 0
                    sel = order[pos:pos + BATCH]; pos += BATCH
                net.step(xp.asarray(wins[sel].astype(np.int64)), xp.asarray(ys[sel].astype(np.int64)), LR)
                if (s + 1) % 200 == 0:
                    try:
                        free_mb = float(xp.cuda.runtime.memGetInfo()[0]) / 1e6 if BACKEND == "cupy" else -1.0
                    except Exception:
                        free_mb = -1.0
                    print("    %s seed %d step %d/%d  %.0fs  (free VRAM %.0f MB)"
                          % ("replay" if use_replay else "no_replay", sd, s + 1, STEPS, time.time() - t0, free_mb),
                          flush=True)
            if BACKEND == "cupy":
                xp.cuda.Stream.null.synchronize()
            hl, ha = net.evaluate(hw, hy)
            arm = "replay" if use_replay else "no_replay"
            print("  %-9s seed %d : AFTER %.4f nats | accuracy %.2f%% (was %.4f / %.2f%%)  %.0fs"
                  % (arm, sd, hl, 100 * ha, base_nats, 100 * base_acc, time.time() - t0), flush=True)
            out["arms"].setdefault(arm, []).append({"seed": sd, "nats": hl, "acc": ha})
    print()
    print("=== VERDICT ===")
    summ = {}
    for arm, rows in out["arms"].items():
        summ[arm] = {"nats": float(np.mean([r["nats"] for r in rows])), "acc": float(np.mean([r["acc"] for r in rows]))}
        print("  %-9s mean : %.4f nats | accuracy %.2f%%" % (arm, summ[arm]["nats"], 100 * summ[arm]["acc"]))
    if "replay" not in summ:
        print("  single-arm run: comparison is against BEFORE only: %+.4f nats, %+.2f accuracy points"
              % (base_nats - summ["no_replay"]["nats"], 100 * (summ["no_replay"]["acc"] - base_acc)))
        out["summary"] = summ
        with open(P + "/lens/runs/OLD-MODEL-REPLAY" + os.environ.get("OLD_TAG", "") + ".json", "w") as f:
            json.dump(out, f, indent=1)
        raise SystemExit(0)
    gap = 100 * (summ["replay"]["acc"] - summ["no_replay"]["acc"])
    dloss = summ["no_replay"]["nats"] - summ["replay"]["nats"]
    print("  replay advantage: %+.2f accuracy points, %+.4f nats" % (gap, dloss))
    if gap < 0.2:
        print("  DID NOT TRANSFER: the small-model replay gain (0.93 points) does not appear on the real model at this budget. "
              "Reported as not transferring, not as a win.")
    else:
        print("  TRANSFERRED: replay is worth %+.2f accuracy points on the real 47.5M model too." % gap)
    out["summary"] = summ
    outfile = P + "/lens/runs/OLD-MODEL-REPLAY" + os.environ.get("OLD_TAG", "") + ".json"
    with open(outfile, "w") as f:
        json.dump(out, f, indent=1)
    print("\nsaved lens/runs/OLD-MODEL-REPLAY.json")


if __name__ == "__main__":
    main()
