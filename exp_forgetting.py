"""CAN WE COPY THE BRAIN'S LEARNING RULE WELL ENOUGH TO STOP FORGETTING?

This is the first experiment in this project that measures the LEARNING METHOD rather than the data. Everything before it
changed what the model ate; this changes how it digests.

THE PROBLEM IT MEASURES. Backprop updates every weight using the whole network's error, so learning task B overwrites the
weights task A needed. That is catastrophic forgetting and it is structural, not a bug: it is why the model cannot be
taught anything after it is trained, and why "keep learning" is currently impossible without retraining from scratch.

THE BRAIN DOES NOT DO THIS. Four mechanisms, and each is one arm here:

  arm 0  plain backprop ............... no mechanism, the control
  arm 1  + replay ..................... hippocampus/cortex: rehearse old experience interleaved with new
  arm 2  + replay + consolidation ..... protect the weights that mattered (importance-weighted penalty)
  arm 3  frozen core, train readout ... cortex stable, only the output layer is plastic

TASKS, chosen so accuracy is exact and checkable, not estimated:
  task A  two-digit ADDITION   "4 7 + 8 5 = 1 3 2"   fixed 10 tokens, 3-digit zero-padded answer
  task B  two-digit SUBTRACTION "4 7 - 1 2 = 0 3 5"
Scored by EXACT match of all three answer tokens. Held-out operand pairs are disjoint from training pairs.

MASTERY GATE (added after the first run was void). The first version gave task A only 4,000 steps, and an instrument probe
then measured that task A is only 23% learned at 4,000 steps and needs 24,000 to reach 94.8% held-out. A model that never
learned A cannot forget it, so that run's "22.5 points of forgetting" measured nothing. The gate below refuses to report a
forgetting number unless A was actually mastered first, and prints VOID_INSUFFICIENT_MASTERY instead.

PREDICTIONS, WRITTEN BEFORE RUNNING (required by project rules):
  P1  arm 0 loses at least 40 points of task-A accuracy after learning B   (forgetting is real and large)
  P2  arm 1 (replay) retains at least 80% of its task-A accuracy
  P3  arm 2 (replay + consolidation) retains at least 90% AND its task-B accuracy is within 5 points of arm 0
  P4  arm 3 (frozen core) retains exactly 100% by construction but learns B at least 10 points WORSE than arm 0
FALSIFIER: if arm 0 forgets less than 10 points, the task pair is too similar and the whole experiment is VOID - it must
then be reported as void, not as a success for any arm.

Run: .venv-gpu/bin/python3 exp_forgetting.py
"""
import json
import os
import sys
import time

import numpy as np

try:
    import cupy as xp
    BACKEND = "cupy"
except Exception:
    xp = np
    BACKEND = "numpy"

V = 14                       # 0-9 digits, 10 +, 11 -, 12 =, 13 unused/pad
PLUS, MINUS, EQ = 10, 11, 12
TOKLEN = 10                  # op1t op1u OP op2t op2u = r2 r1 r0
ND = 3 * V
D, H = 32, 256               # embedding width, hidden width
STEPS_A = STEPS_B = 24000          # measured by exp_mastery_probe.py: 24,000 steps -> held 94.8%
BATCH = 64
LR = 0.05
SEED = 7


def make_examples(op, n_pairs, rng, exclude=None):
    """Exact, verifiable arithmetic. No estimation anywhere: the label is computed, then checked."""
    seen, out = set(), []
    while len(out) < n_pairs:
        a = int(rng.integers(0, 100))
        b = int(rng.integers(0, 100))
        if op == "-" and b > a:
            a, b = b, a
        key = (a, b)
        if key in seen or (exclude is not None and key in exclude):
            continue
        seen.add(key)
        r = a + b if op == "+" else a - b
        toks = [a // 10, a % 10, PLUS if op == "+" else MINUS, b // 10, b % 10, EQ,
                (r // 100) % 10, (r // 10) % 10, r % 10]
        out.append(toks)
    return np.array(out, dtype=np.int64), seen


def split_pairs(op, n_train, n_held, rng):
    """Disjoint operand pairs, so a held-out score cannot be contaminated by a memorised pair."""
    tr, used = make_examples(op, n_train, rng)
    he, _ = make_examples(op, n_held, rng, exclude=used)
    overlap = set(map(tuple, tr[:, :5].tolist())) & set(map(tuple, he[:, :5].tolist()))
    assert not overlap, "SPLIT LEAK: %d shared operand pairs" % len(overlap)
    return tr, he


class Net:
    def __init__(self, seed=SEED):
        r = np.random.default_rng(seed)
        self.p = {
            "E": xp.asarray(r.standard_normal((V, D)) * 0.1, dtype=xp.float32),
            "W1": xp.asarray(r.standard_normal((5 * D, H)) * (2.0 / (5 * D)) ** 0.5, dtype=xp.float32),
            "b1": xp.zeros(H, dtype=xp.float32),
            "W2": xp.asarray(r.standard_normal((H, ND)) * (2.0 / H) ** 0.5, dtype=xp.float32),
            "b2": xp.zeros(ND, dtype=xp.float32),
        }
        self.init = {k: v.copy() for k, v in self.p.items()}

    def forward(self, x):
        """x: (B, 9) prefix tokens. Returns logits (B,3,V) and cache for backward."""
        B = x.shape[0]
        flat = self.p["E"][x[:, :5]].reshape(B, 5 * D)
        z1 = flat @ self.p["W1"] + self.p["b1"]
        h1 = xp.maximum(z1, 0)
        logits = (h1 @ self.p["W2"] + self.p["b2"]).reshape(B, 3, V)
        return logits, (x, flat, z1, h1)

    def loss_and_grads(self, x, y, penalty=None):
        B = x.shape[0]
        logits, (x_, flat, z1, h1) = self.forward(x)
        z = logits - logits.max(axis=2, keepdims=True)
        ex = xp.exp(z)
        prob = ex / ex.sum(axis=2, keepdims=True)
        ll = 0.0
        for t in range(3):
            ll += float(-xp.log(prob[xp.arange(B), t, y[:, t]] + 1e-12).mean())
        loss = ll / 3.0
        d = prob.copy()
        for t in range(3):
            d[xp.arange(B), t, y[:, t]] -= 1.0
        d /= (3.0 * B)
        dflat = d.reshape(B, ND)
        g = {"W2": h1.T @ dflat, "b2": dflat.sum(axis=0)}
        dz1 = (dflat @ self.p["W2"].T) * (z1 > 0)
        g["W1"] = flat.T @ dz1
        g["b1"] = dz1.sum(axis=0)
        dE = xp.zeros_like(self.p["E"])
        xp.add.at(dE, x[:, :5], (dz1 @ self.p["W1"].T).reshape(B, 5, D))
        g["E"] = dE
        if penalty is not None:
            ref, imp, lam = penalty
            for k in self.p:
                diff = self.p[k] - ref[k]
                loss += float(lam * (imp[k] * diff * diff).sum())
                g[k] = g[k] + 2.0 * lam * imp[k] * diff
        return loss, g

    def accuracy(self, toks, batch=256):
        """EXACT match of all three answer tokens. No estimation."""
        ok = 0
        for i in range(0, len(toks), batch):
            chunk = xp.asarray(toks[i:i + batch])
            logits, _ = self.forward(chunk[:, :6])
            pred = logits.argmax(axis=2)
            ok += int((pred == chunk[:, 6:9]).all(axis=1).sum())
        return ok / len(toks)


def train(net, toks, steps, rng, penalty=None, freeze=(), replay=None, replay_frac=0.5):
    order, pos = rng.permutation(len(toks)), 0
    blues = []
    for _ in range(steps):
        if pos + BATCH > len(order):
            order, pos = rng.permutation(len(toks)), 0
        sel = order[pos:pos + BATCH]
        pos += BATCH
        xb = toks[sel, :6]
        yb = toks[sel, 6:9]
        if replay is not None:
            n_rep = int(BATCH * replay_frac)
            rid = rng.integers(0, len(replay), size=n_rep)
            xb = np.concatenate([xb, replay[rid, :6]])
            yb = np.concatenate([yb, replay[rid, 6:9]])
        loss, g = net.loss_and_grads(xp.asarray(xb), xp.asarray(yb), penalty)
        for k in net.p:
            if k in freeze:
                continue
            net.p[k] = net.p[k] - LR * g[k]
        blues.append(loss)
    return float(np.mean(blues[-200:]))


def run_arm(name, A_tr, A_he, B_tr, B_he, arm, seed=SEED):
    rng = np.random.default_rng(seed)
    net = Net(seed=seed)
    t0 = time.time()
    train(net, A_tr, STEPS_A, rng)
    accA_before = net.accuracy(A_he)
    wA = {k: v.copy() for k, v in net.p.items()}
    imp = {k: xp.abs(net.p[k] - net.init[k]) + 1e-3 for k in net.p}

    replay = A_tr if arm in ("replay", "replay_consolidation") else None
    penalty = (wA, imp, 0.05) if arm == "replay_consolidation" else None
    freeze = ("W1", "b1", "E") if arm == "frozen_core" else ()
    lossB = train(net, B_tr, STEPS_B, rng, penalty=penalty, freeze=freeze, replay=replay)

    accA_after = net.accuracy(A_he)
    accB = net.accuracy(B_he)
    dt = time.time() - t0
    print("  %-22s A before %.1f%%  A after %.1f%%  FORGET %+5.1f pts   B %.1f%%   loss %.3f  %.0fs"
          % (name, 100 * accA_before, 100 * accA_after, 100 * (accA_before - accA_after),
             100 * accB, lossB, dt), flush=True)
    return {"arm": name, "accA_before": accA_before, "accA_after": accA_after,
            "forget_points": accA_before - accA_after, "accB": accB, "lossB": lossB, "seconds": dt}


def main():
    print("=== DOES COPYING THE BRAIN'S LEARNING RULE STOP FORGETTING? %s ===" % time.strftime("%Y-%m-%d %H:%M:%S"))
    print("backend %s | two-digit add then subtract | exact-match scoring | V=%d D=%d H=%d steps %d+%d"
          % (BACKEND, V, D, H, STEPS_A, STEPS_B))
    print()
    rng = np.random.default_rng(1234)
    A_tr, A_he = split_pairs("+", 4000, 400, rng)
    B_tr, B_he = split_pairs("-", 4000, 400, rng)
    print("  task A: %d train / %d held operand pairs (disjoint, asserted)" % (len(A_tr), len(A_he)))
    print("  task B: %d train / %d held operand pairs (disjoint, asserted)" % (len(B_tr), len(B_he)))
    print()
    arms = [("plain backprop", "plain"), ("+ replay", "replay"),
            ("+ replay + consolidation", "replay_consolidation"), ("frozen core, readout only", "frozen_core")]
    res = [run_arm(n, A_tr, A_he, B_tr, B_he, a) for n, a in arms]

    print()
    print("=== MASTERY GATE ===")
    plain0 = res[0]
    if plain0["accA_before"] < 0.90:
        print("  VOID_INSUFFICIENT_MASTERY: task A reached only %.1f%% held-out before task B began, so forgetting cannot be "
              "measured. No arm may be credited. Raise STEPS_A." % (100 * plain0["accA_before"]))
        with open("lens/runs/FORGETTING-VOID.txt", "w") as f:
            f.write("VOID_INSUFFICIENT_MASTERY: accA_before %.4f < 0.90\n" % plain0["accA_before"])
        return
    print("  PASSED: task A was mastered to %.1f%% held-out before task B, so there is a skill to forget."
          % (100 * plain0["accA_before"]))
    print()
    print("=== VERDICT ===")
    plain, rep, cons, frozen = res
    print("  P1 arm 0 loses >=40 pts of A      : %s  (lost %.1f points)"
          % ("MET" if plain["forget_points"] >= 0.40 else "NOT MET", 100 * plain["forget_points"]))
    print("  P2 replay retains >=80%% of A     : %s  (retains %.1f%%)"
          % ("MET" if rep["accA_after"] / max(rep["accA_before"], 1e-9) >= 0.80 else "NOT MET",
             100 * rep["accA_after"] / max(rep["accA_before"], 1e-9)))
    ratio_c = cons["accA_after"] / max(cons["accA_before"], 1e-9)
    p3 = ratio_c >= 0.90 and (plain["accB"] - cons["accB"]) <= 0.05
    print("  P3 consolidation retains >=90%% and B within 5 pts: %s  (retains %.1f%%, B gap %+.1f pts)"
          % ("MET" if p3 else "NOT MET", 100 * ratio_c, 100 * (cons["accB"] - plain["accB"])))
    p4 = frozen["accA_after"] >= 0.999 * frozen["accA_before"] and (plain["accB"] - frozen["accB"]) >= 0.10
    print("  P4 frozen core keeps A but loses >=10 pts of B   : %s  (A %.1f%%, B gap %+.1f pts)"
          % ("MET" if p4 else "NOT MET", 100 * frozen["accA_after"], 100 * (plain["accB"] - frozen["accB"])))
    print()
    if plain["forget_points"] < 0.10:
        print("  FALSIFIER FIRED: the plain arm forgot only %.1f points, so this task pair is too easy to test forgetting. "
              "The experiment is VOID and no arm may be credited." % (100 * plain["forget_points"]))
    else:
        best = max(res, key=lambda r: (r["accA_after"] / max(r["accA_before"], 1e-9)) + r["accB"])
        print("  ORIGINALITY CHECK: forgetting is real (plain lost %.1f points). Best retention-plus-learning arm: %s "
              "(keeps %.1f%% of A, learns B to %.1f%%)."
              % (100 * plain["forget_points"], best["arm"],
                 100 * best["accA_after"] / max(best["accA_before"], 1e-9), 100 * best["accB"]))
    os.makedirs("lens/runs", exist_ok=True)
    with open("lens/runs/FORGETTING.json", "w") as f:
        json.dump({"backend": BACKEND, "arms": res, "steps": [STEPS_A, STEPS_B], "V": V, "D": D, "H": H,
                   "lr": LR, "batch": BATCH, "seed": SEED, "params":
                   int(V * D + 5 * D * H + H + H * ND + ND)}, f, indent=1)
    print("\nsaved lens/runs/FORGETTING.json")


if __name__ == "__main__":
    main()
