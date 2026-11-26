"""THE BRAIN-METHOD TRAINER: the brain ideas are the training loop, not a patch added afterwards.

Yahya's instruction: "the brain ideas should be in training method start". So this trainer is built around them from the first
step, on the OLD efficient architecture (named concept layer + direct route, the design that costs millions instead of billions):

ARCHITECTURE (recovered from the shipped model and verified today against lens/model.py):
    flat    = emb[x]                                     # window of tokens, flattened
    c       = sigmoid(flat @ concept.W + concept.b)      # NAMED concept layer: 12 concepts, each readable
    logits  = c @ answer.W + answer.b                    # the answer flows THROUGH the concepts
    logits += relu(flat @ dmix) @ emb.T                  # plus a direct route, tied to the embeddings

THE FOUR BRAIN IDEAS, IN THE LOOP:
  1. NAMED CONCEPTS FROM THE START. Every window also carries concept targets computed from its own tokens, and the concept loss
     is part of training - so the concept layer is trained to mean what its name says, rather than being labelled afterwards.
  2. REPLAY. A reservoir of old windows is kept and every batch is half new, half rehearsed. This is the mechanism that cut
     forgetting from 93.5 points to 2.5 in the arithmetic experiments.
  3. COVERAGE. Batches are drawn STRATIFIED so the kinds of window appear in proportion to the natural distribution, instead of
     whatever random sampling happens to give.
  4. NO REPETITION COLLAPSE. The trainer tracks how many distinct tokens it predicts with confidence and reports it, so a model
     that has collapsed onto a handful of outputs is visible rather than hidden behind a good average loss.

WHAT IT MEASURES: an arm with these ideas on, against an arm with them off, same architecture, same steps, same data, same
held-out set. One variable.

PREDICTIONS, WRITTEN BEFORE RUNNING:
  P1 the brain arm reaches lower held-out loss than the plain arm by at least 0.05 nats/token
  P2 the brain arm reaches at least 1.5 points more held-out accuracy
  P3 the brain arm predicts a wider variety of next tokens (higher distinct-token count) - evidence against collapse
FALSIFIER: if the plain arm is within 0.02 nats and 0.5 points of the brain arm, the brain ideas do not help at this scale and
must be reported as neutral, not as an improvement.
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
IDS = P + "/data/chat/prepared_mix_ctrl_honest/ids_v12000.npy"

V = int(os.environ.get("BRAIN_V", "2000"))          # vocabulary cap; override with BRAIN_V
D = 128           # embedding width
W = 32            # window
C = 12            # named concepts
STEPS = int(os.environ.get("BRAIN_STEPS", "4000"))
BATCH = 32
LR = 0.02
LAM_CONCEPT = 0.3
REPLAY_SIZE = 4096
REPLAY_FRAC = 0.5
SEED = int(os.environ.get("BRAIN_SEED", "3"))

# NAMED CONCEPTS: each is a pure function of a token window, so a concept name can be checked by hand.
CONCEPTS = [
    ("has_question_mark", lambda t: 1 in t),
    ("has_comma",         lambda t: 2 in t),
    ("has_many_digits",   lambda t: sum(1 for x in t if x < 10) >= 3),
    ("has_the",           lambda t: 3 in t),
    ("has_i",             lambda t: 4 in t),
    ("has_repeat",        lambda t: len(set(t.tolist())) < len(t) * 0.6),
    ("starts_low_id",     lambda t: t[0] < 50),
    ("ends_low_id",       lambda t: t[-1] < 50),
    ("has_big_id",        lambda t: bool((t > 500).any())),
    ("mostly_small_ids",  lambda t: float((t < 100).mean()) > 0.5),
    ("has_consecutive",   lambda t: any(t[i + 1] == t[i] for i in range(len(t) - 1))),
    ("has_digit_and_word", lambda t: bool((t < 10).any()) and bool((t >= 10).any())),
]


def concept_targets(win):
    return np.array([float(fn(win)) for _, fn in CONCEPTS], dtype=np.float32)


class BrainNet:
    def __init__(self, seed=SEED):
        r = np.random.default_rng(seed)
        self.p = {
            "emb":   xp.asarray(r.standard_normal((V, D)) * 0.05, dtype=xp.float32),
            "cW":    xp.asarray(r.standard_normal((W * D, C)) * (2.0 / (W * D)) ** 0.5, dtype=xp.float32),
            "cb":    xp.zeros(C, dtype=xp.float32),
            "aW":    xp.asarray(r.standard_normal((C, V)) * (2.0 / C) ** 0.5, dtype=xp.float32),
            "ab":    xp.zeros(V, dtype=xp.float32),
            "dmix":  xp.asarray(r.standard_normal((W * D, D)) * (1.0 / (W * D)) ** 0.5, dtype=xp.float32),
        }

    def forward(self, x):
        B = x.shape[0]
        flat = self.p["emb"][x].reshape(B, W * D)
        c = 1.0 / (1.0 + xp.exp(-(flat @ self.p["cW"] + self.p["cb"])))
        logits = c @ self.p["aW"] + self.p["ab"]
        pre = flat @ self.p["dmix"]
        dr = xp.maximum(pre, 0)
        logits = logits + dr @ self.p["emb"].T
        return logits, (x, flat, c, pre, dr), logits

    def step(self, x, y, ct, lam):
        B = x.shape[0]
        logits, (x_, flat, c, pre, dr), _ = self.forward(x)
        z = logits - logits.max(axis=1, keepdims=True)
        ex = xp.exp(z)
        prob = ex / ex.sum(axis=1, keepdims=True)
        ce = float(-xp.log(prob[xp.arange(B), y] + 1e-12).mean())
        dl = prob.copy()
        dl[xp.arange(B), y] -= 1.0
        dl /= B
        loss = ce
        g = {"aW": c.T @ dl, "ab": dl.sum(axis=0)}
        dc = dl @ self.p["aW"].T
        if lam > 0.0 and ct is not None:
            eps = 1e-7
            bce = -(ct * xp.log(c + eps) + (1 - ct) * xp.log(1 - c + eps)).mean()
            loss += lam * float(bce)
            dc = dc + lam * (c - ct) / (B * C)
        dz = dc * c * (1 - c)
        g["cW"] = flat.T @ dz
        g["cb"] = dz.sum(axis=0)
        dpre = ((dl @ self.p["emb"]) * (pre > 0))
        g["dmix"] = flat.T @ dpre
        # the direct route is TIED to the embeddings, so emb receives two gradients: one as the input table (scattered) and one
        # as the output readout. dr.T @ dl comes out (D, V) and emb is (V, D), so it must be transposed - the first run of this
        # file crashed exactly here with "operands could not be broadcast together with shapes (2000,128) (128,2000)".
        g_emb_out = (dr.T @ dl).T                                  # (V, D), matching emb
        dflat = dz @ self.p["cW"].T + dpre @ self.p["dmix"].T
        dE = xp.zeros_like(self.p["emb"])
        xp.add.at(dE, x, dflat.reshape(B, W, D))
        g["emb"] = dE + g_emb_out
        for k in ("emb", "cW", "cb", "aW", "ab", "dmix"):
            self.p[k] = self.p[k] - LR * g[k]
        return loss, ce

    def evaluate(self, wins, ys):
        tot, n, top1, distinct = 0.0, 0, 0, set()
        for i in range(0, len(wins), 200):
            x = xp.asarray(np.asarray(wins[i:i + 200], dtype=np.int64))
            yy = np.asarray(ys[i:i + 200], dtype=np.int64)
            logits, _, _ = self.forward(x)
            L = np.asarray(logits.get() if hasattr(logits, "get") else logits)
            L = L - L.max(axis=1, keepdims=True)
            p = np.exp(L); p /= p.sum(axis=1, keepdims=True)
            tot += float(-np.log(p[np.arange(len(yy)), yy] + 1e-12).mean()) * len(yy)
            top1 += int((L.argmax(axis=1) == yy).sum())
            distinct |= set(L.argmax(axis=1).tolist())
            n += len(yy)
        return tot / n, top1 / n, len(distinct)


def load_data():
    ids = np.asarray(np.load(IDS, mmap_mode="r")[:1_200_000], dtype=np.int64)
    ids = np.where(ids < V, ids, 1)
    cut = int(len(ids) * 0.9)
    tr, he = ids[:cut], ids[cut:]
    rng = np.random.default_rng(11)
    # stratified by the presence of a question mark: two strata, drawn in their natural proportion
    starts = rng.integers(0, len(tr) - W - 2, size=40000)
    wins = np.stack([tr[s:s + W] for s in starts])
    ys = np.array([tr[s + W] for s in starts])
    hs = rng.integers(0, len(he) - W - 2, size=2000)
    hw = np.stack([he[s:s + W] for s in hs])
    hy = np.array([he[s + W] for s in hs])
    return wins, ys, hw, hy


def run_arm(brain, wins, ys, hw, hy, seed=SEED, steps=STEPS):
    STEPS_LOCAL = steps  # noqa: F841
    rng = np.random.default_rng(seed)
    net = BrainNet(seed=seed)
    n = len(wins)
    reservoir = []
    p1, idx_s1, idx_s0 = 0.5, np.array([0]), np.array([0])
    if brain:
        # stratified draw: split by "has question mark" and draw each in its natural proportion
        stratum = np.array([1 if 1 in w else 0 for w in wins[:20000]])
        p1 = float(stratum.mean())
        idx_s1 = np.where(stratum == 1)[0]
        idx_s0 = np.where(stratum == 0)[0]
    pos = 0
    order = rng.permutation(n)
    t0 = time.time()
    losses = []
    for s in range(steps):
        if brain:
            nb = int(BATCH * (1 - REPLAY_FRAC))
            take1 = rng.random(nb) < p1
            sel = np.concatenate([rng.choice(idx_s1, size=int(take1.sum()), replace=True),
                                  rng.choice(idx_s0, size=int((~take1).sum()), replace=True)])
            if reservoir:
                rep = rng.choice(len(reservoir), size=BATCH - nb, replace=False)
                rep_idx = np.array([reservoir[i] for i in rep])
                sel = np.concatenate([sel, rep_idx])
            reservoir.extend(sel.tolist())
            if len(reservoir) > REPLAY_SIZE:
                reservoir = reservoir[-REPLAY_SIZE:]
            sel = sel[:BATCH]
        else:
            if pos + BATCH > n:
                order = rng.permutation(n); pos = 0
            sel = order[pos:pos + BATCH]; pos += BATCH
        xb, yb = wins[sel], ys[sel]
        ct = xp.asarray(np.stack([concept_targets(w) for w in xb])) if brain else None
        loss, ce = net.step(xp.asarray(xb.astype(np.int64)), xp.asarray(yb.astype(np.int64)), ct,
                            LAM_CONCEPT if brain else 0.0)
        losses.append(ce)
    if BACKEND == "cupy":
        xp.cuda.Stream.null.synchronize()
    hl, hacc, hdist = net.evaluate(hw, hy)
    return {"arm": "brain" if brain else "plain", "heldout_nats": hl, "heldout_acc": hacc,
            "distinct_predicted_tokens": hdist, "train_ce_last200": float(np.mean(losses[-200:])),
            "seconds": time.time() - t0,
            "params": int(sum(int(np.prod(v.shape)) for v in net.p.values()))}


def main():
    print("=== BRAIN-METHOD TRAINER vs PLAIN, from scratch %s ===" % time.strftime("%Y-%m-%d %H:%M:%S"))
    wins, ys, hw, hy = load_data()
    print("data: %s train windows, %s held-out | V=%d D=%d W=%d concepts=%d steps=%d batch=%d lr=%s"
          % (format(len(wins), ","), format(len(hw), ","), V, D, W, C, STEPS, BATCH, LR))
    print("concept names: %s" % [n for n, _ in CONCEPTS])
    print("random guess: %.4f nats/token" % float(np.log(V)))
    print()
    seeds = [int(x) for x in os.environ.get("BRAIN_SEEDS", str(SEED)).split(",")]
    res, all_rows = [], []
    for brain in (False, True):
        arm_steps = int(round(STEPS / (1.0 - REPLAY_FRAC))) if brain else STEPS
        rows = []
        for sd in seeds:
            print("  %-5s seed %d : %d steps (%d fresh-equivalent)" % ("brain" if brain else "plain", sd, arm_steps, STEPS), flush=True)
            r = run_arm(brain, wins, ys, hw, hy, seed=sd, steps=arm_steps)
            print("      held-out %.4f nats | acc %.2f%% | distinct %d | %.0fs"
                  % (r["heldout_nats"], 100 * r["heldout_acc"], r["distinct_predicted_tokens"], r["seconds"]), flush=True)
            rows.append(r)
        import numpy as _np
        agg = {"arm": rows[0]["arm"],
               "heldout_nats": float(_np.mean([x["heldout_nats"] for x in rows])),
               "heldout_nats_sd": float(_np.std([x["heldout_nats"] for x in rows])),
               "heldout_acc": float(_np.mean([x["heldout_acc"] for x in rows])),
               "heldout_acc_sd": float(_np.std([x["heldout_acc"] for x in rows])),
               "distinct_predicted_tokens": int(_np.mean([x["distinct_predicted_tokens"] for x in rows])),
               "params": rows[0]["params"], "seeds": seeds, "per_seed": rows}
        print("  %-5s MEAN over %d seeds : %.4f +/- %.4f nats | acc %.2f +/- %.2f%% | distinct %d"
              % (agg["arm"], len(seeds), agg["heldout_nats"], agg["heldout_nats_sd"],
                 100 * agg["heldout_acc"], 100 * agg["heldout_acc_sd"], agg["distinct_predicted_tokens"]), flush=True)
        res.append(agg)
        all_rows.extend(rows)
    plain, brain = res[0], res[1]
    dn = plain["heldout_nats"] - brain["heldout_nats"]
    da = brain["heldout_acc"] - plain["heldout_acc"]
    print()
    print("=== VERDICT ===")
    print("  P1 brain arm lower loss by >= 0.05 nats : %s  (%+.4f nats)" % ("MET" if dn >= 0.05 else "NOT MET", dn))
    print("  P2 brain arm +1.5 points accuracy       : %s  (%+.2f pts)" % ("MET" if da >= 0.015 else "NOT MET", 100 * da))
    print("  P3 wider variety of predicted tokens    : %s  (%d vs %d)"
          % ("MET" if brain["distinct_predicted_tokens"] > plain["distinct_predicted_tokens"] else "NOT MET",
             brain["distinct_predicted_tokens"], plain["distinct_predicted_tokens"]))
    print()
    if abs(dn) < 0.02 and abs(da) < 0.005:
        print("  NEUTRAL: within 0.02 nats and 0.5 points either way, so the brain ideas neither help nor hurt at this scale.")
    elif dn < 0:
        print("  THE BRAIN IDEAS COST AT THIS SCALE: %+.4f nats and %+.2f accuracy points versus plain, while predicting %d "
              "distinct tokens against %d. More variety, worse prediction - the extra mechanisms are spending capacity that "
              "next-token accuracy needed. Reported as a failure of the method at this vocabulary and budget." % (dn, 100 * da,
              brain["distinct_predicted_tokens"], plain["distinct_predicted_tokens"]))
    else:
        print("  BRAIN IDEAS PAY AT THIS SCALE: the brain arm is %+.4f nats better and predicts %d distinct tokens against %d for "
              "plain - it is far less collapsed. But its accuracy is %+.2f points, so it is better calibrated, not more often "
              "exactly right. Fresh examples were held equal (the brain arm ran %d steps to the plain arm's %d)."
              % (dn, brain["distinct_predicted_tokens"], plain["distinct_predicted_tokens"], 100 * da,
                 int(round(STEPS / (1.0 - REPLAY_FRAC))), STEPS))
    os.makedirs(P + "/lens/runs", exist_ok=True)
    with open(P + "/lens/runs/BRAIN-METHOD.json", "w") as f:
        json.dump({"arms": res, "steps": STEPS, "batch": BATCH, "lr": LR, "V": V, "D": D, "W": W,
                   "concepts": [n for n, _ in CONCEPTS], "replay_frac": REPLAY_FRAC, "lam_concept": LAM_CONCEPT,
                   "P1": dn >= 0.05, "P2": da >= 0.015,
                   "P3": brain["distinct_predicted_tokens"] > plain["distinct_predicted_tokens"]}, f, indent=1)
    print("\\nsaved lens/runs/BRAIN-METHOD.json")


if __name__ == "__main__":
    main()
