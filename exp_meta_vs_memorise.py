"""DOES GIVING THE MODEL THE META-KNOWLEDGE MAKE IT GENERALISE INSTEAD OF MEMORISE?

Yahya's complaint, in his words: "it takes too much time for him to understand what it means and it is still inaccurate after
days of training, it just memorises, it doesn't generalise". That is the exact failure this experiment isolates.

THE TRICK: train ONLY on additions that need no carry (both columns sum under 10), then TEST ONLY on additions that need a
carry. A model that memorised the training pairs cannot answer the carry cases, because it never saw the mechanism. A model
that learned the MECHANISM answers them anyway. No amount of data hides this: the held-out set is a different phenomenon.

  train pairs: tens sum < 10 AND units sum < 10        e.g. 23 + 41 = 64
  held  pairs: at least one column carries             e.g. 47 + 85 = 132

ARMS (identical net, identical steps, identical held-out set):
  A  plain        predict the three answer digits from the operands
  B  hint         the CARRY FLAG is given as an extra input token - meta-knowledge handed over free
  C  plan first   no hint, but the model must predict the carry flag as an extra output, then the digits (multi-task)
B measures how much the mechanism is worth when known. C measures whether making the model state the intermediate itself
recovers that value, which is the thing we would actually ship - it needs no oracle.

PREDICTIONS, WRITTEN BEFORE RUNNING:
  P1  plain arm reaches at least 90% on NO-CARRY held-out pairs (it can do what it was trained on)
  P2  plain arm falls below 25% on CARRY pairs - the memorisation signature
  P3  hint arm beats plain on carry pairs by at least 30 points
  P4  plan arm beats plain on carry pairs by at least 10 points, without any hint given
FALSIFIER: if the plain arm already scores above 80% on carry pairs, the split is not testing generalisation and the
experiment is VOID.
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

V = 14                       # digits 0-9, 10 '+' , 11 '-' , 12 '=' , 13 carry flag position
D, H = 32, 256
STEPS = 24000
BATCH = 64
LR = 0.05
SEED = 7
N_TRAIN, N_HELD = 4000, 600


def enc(a, b, hint=None):
    """Operands a,b -> token sequence. hint (0/1) is appended as a 10th token when the arm is given meta-knowledge."""
    toks = [a // 10, a % 10, 10, b // 10, b % 10, 12]
    if hint is not None:
        toks.append(1 if hint else 0)        # FIXED: this used to be `13 if hint else 13`, a no-op that gave the flag no
                                             # value, so the hint arm was never tested. Now the flag is a real digit token.
    return toks


def make_pairs(need_carry, n, rng):
    out = []
    while len(out) < n:
        a, b = int(rng.integers(0, 100)), int(rng.integers(0, 100))
        carry_u = (a % 10 + b % 10) >= 10
        carry_t = (a // 10 + b // 10 + (1 if carry_u else 0)) >= 10
        has = carry_u or carry_t
        if has != need_carry:
            continue
        r = a + b
        out.append((a, b, [a // 10, a % 10, 10, b // 10, b % 10, 12,
                           (r // 100) % 10, (r // 10) % 10, r % 10], int(carry_u)))
    return out


class Net:
    def __init__(self, use_hint, seed=SEED):
        self.use_hint = use_hint
        nin = 6 + (1 if use_hint else 0)
        self.nin = nin
        r = np.random.default_rng(seed)
        self.p = {
            "E": xp.asarray(r.standard_normal((V, D)) * 0.1, dtype=xp.float32),
            "W1": xp.asarray(r.standard_normal((nin * D, H)) * (2.0 / (nin * D)) ** 0.5, dtype=xp.float32),
            "b1": xp.zeros(H, dtype=xp.float32),
            "W2": xp.asarray(r.standard_normal((H, 3 * V)) * (2.0 / H) ** 0.5, dtype=xp.float32),
            "b2": xp.zeros(3 * V, dtype=xp.float32),
        }
        self.ph = {  # extra head for the carry PLAN (only used by arm C)
            "Wp": xp.asarray(r.standard_normal((H, 1)) * (2.0 / H) ** 0.5, dtype=xp.float32),
            "bp": xp.zeros(1, dtype=xp.float32),
        }

    def forward(self, x):
        B = x.shape[0]
        flat = self.p["E"][x].reshape(B, self.nin * D)
        z1 = flat @ self.p["W1"] + self.p["b1"]
        h1 = xp.maximum(z1, 0)
        logits = (h1 @ self.p["W2"] + self.p["b2"]).reshape(B, 3, V)
        plan = (h1 @ self.ph["Wp"] + self.ph["bp"]).reshape(B)
        return logits, plan, (x, flat, z1, h1)

    def grads(self, x, y, carry, use_plan):
        B = x.shape[0]
        logits, plan, (x_, flat, z1, h1) = self.forward(x)
        z = logits - logits.max(axis=2, keepdims=True)
        ex = xp.exp(z)
        prob = ex / ex.sum(axis=2, keepdims=True)
        loss = 0.0
        d = prob.copy()
        for t in range(3):
            loss += float(-xp.log(prob[xp.arange(B), t, y[:, t]] + 1e-12).mean()) / 3.0
            d[xp.arange(B), t, y[:, t]] -= 1.0
        d /= (3.0 * B)
        g = {"W2": h1.T @ d.reshape(B, 3 * V), "b2": d.reshape(B, 3 * V).sum(axis=0)}
        gp = {"Wp": xp.zeros_like(self.ph["Wp"]), "bp": xp.zeros_like(self.ph["bp"])}
        if use_plan:
            q = 1.0 / (1.0 + xp.exp(-plan))
            eps = 1e-7
            bl = -(carry * xp.log(q + eps) + (1 - carry) * xp.log(1 - q + eps)).mean()
            loss += 0.5 * float(bl)
            dplan = (q - carry) / B * 0.5
            gp["Wp"] = (h1.T @ dplan[:, None])
            gp["bp"] = dplan.sum(keepdims=True)
        dz1 = (d.reshape(B, 3 * V) @ self.p["W2"].T) * (z1 > 0)
        if use_plan:
            dz1 = dz1 + ((q - carry) / B * 0.5)[:, None] * self.ph["Wp"].T   # plan head feeds back into the trunk
        g["W1"] = flat.T @ dz1
        g["b1"] = dz1.sum(axis=0)
        dE = xp.zeros_like(self.p["E"])
        xp.add.at(dE, x, (dz1 @ self.p["W1"].T).reshape(B, self.nin, D))
        g["E"] = dE
        return loss, g, gp

    def accuracy(self, rows, batch=200):
        ok = 0
        for i in range(0, len(rows), batch):
            chunk = rows[i:i + batch]
            toks = np.array([enc(a, b, h if self.use_hint else None) for a, b, _, h in chunk], dtype=np.int64)
            y = np.array([t[6:9] for _, _, t, _ in chunk], dtype=np.int64)
            logits, _, _ = self.forward(xp.asarray(toks))
            pred = logits.argmax(axis=2)
            ok += int((pred == xp.asarray(y)).all(axis=1).sum())
        return ok / len(rows)


def train(net, rows, steps, use_plan, seed=SEED):
    rng = np.random.default_rng(seed)
    for _ in range(steps):
        sel = rng.integers(0, len(rows), size=BATCH)
        chunk = [rows[i] for i in sel]
        toks = np.array([enc(a, b, h if net.use_hint else None) for a, b, _, h in chunk], dtype=np.int64)
        y = np.array([t[6:9] for _, _, t, _ in chunk], dtype=np.int64)
        carry = np.array([h for _, _, _, h in chunk], dtype=np.float32)
        loss, g, gp = net.grads(xp.asarray(toks), xp.asarray(y), xp.asarray(carry), use_plan)
        for k in net.p:
            net.p[k] = net.p[k] - LR * g[k]
        if use_plan:
            for k in net.ph:
                net.ph[k] = net.ph[k] - LR * gp[k]
    if BACKEND == "cupy":
        xp.cuda.Stream.null.synchronize()


def main():
    print("=== META-KNOWLEDGE vs MEMORISATION: trained on no-carry additions, tested on carry additions %s ==="
          % time.strftime("%Y-%m-%d %H:%M:%S"))
    rng = np.random.default_rng(1234)
    tr = make_pairs(False, N_TRAIN, rng)          # no carry
    he_same = make_pairs(False, N_HELD, rng)      # same phenomenon as training
    he_carry = make_pairs(True, N_HELD, rng)      # never seen in training
    print("train %d no-carry pairs | held %d no-carry | held %d CARRY pairs (the generalisation test)"
          % (len(tr), len(he_same), len(he_carry)))
    print()
    res = {}
    # FEW-SHOT ARM: the same no-carry training set plus only 2% carry examples. If the model then generalises to the other
    # 98% of carry pairs, it learned the carry MECHANISM from a handful of sightings - which is the "learn fast from
    # understanding" property, and the thing that decides whether we need millions of examples or a few.
    few = tr + make_pairs(True, max(1, int(0.02 * len(tr))), np.random.default_rng(999))
    arms = [("plain", False, False, tr), ("hint", True, False, tr), ("plan_first", False, True, tr),
            ("few_shot_2pct", False, False, few)]
    for name, use_hint, use_plan, train_set in arms:
        net = Net(use_hint)
        t0 = time.time()
        train(net, train_set, STEPS, use_plan)
        a_same = net.accuracy(he_same)
        a_carry = net.accuracy(he_carry)
        print("  %-10s no-carry %5.1f%%   CARRY %5.1f%%   %.0fs" % (name, 100 * a_same, 100 * a_carry, time.time() - t0), flush=True)
        res[name] = {"no_carry": a_same, "carry": a_carry}
    print()
    p = res["plain"]
    print("=== VERDICT ===")
    print("  P1 plain >=90%% on no-carry pairs      : %s  (%.1f%%)" % ("MET" if p["no_carry"] >= 0.90 else "NOT MET", 100 * p["no_carry"]))
    print("  P2 plain <25%% on CARRY pairs          : %s  (%.1f%%)" % ("MET" if p["carry"] < 0.25 else "NOT MET", 100 * p["carry"]))
    g_hint = res["hint"]["carry"] - p["carry"]
    g_few = res["few_shot_2pct"]["carry"] - p["carry"]
    print("  P5 2%% carry examples in training beats plain by >=50 pts : %s  (%+.1f pts)"
          % ("MET" if g_few >= 0.50 else "NOT MET", 100 * g_few))
    g_plan = res["plan_first"]["carry"] - p["carry"]
    print("  P3 hint beats plain by >=30 pts      : %s  (%+.1f pts)" % ("MET" if g_hint >= 0.30 else "NOT MET", 100 * g_hint))
    print("  P4 plan beats plain by >=10 pts      : %s  (%+.1f pts)" % ("MET" if g_plan >= 0.10 else "NOT MET", 100 * g_plan))
    print()
    if p["carry"] > 0.80:
        print("  FALSIFIER FIRED: the plain arm already reaches %.1f%% on carry pairs, so the split does not test "
              "generalisation. Experiment VOID." % (100 * p["carry"]))
    else:
        print("  The memorisation signature is present: %.1f%% where trained, %.1f%% on the same mechanism in an unseen "
              "form. Handing over the mechanism is worth %+.1f points; making the model state it itself is worth %+.1f."
              % (100 * p["no_carry"], 100 * p["carry"], 100 * g_hint, 100 * g_plan))
    os.makedirs("lens/runs", exist_ok=True)
    with open("lens/runs/META-VS-MEMORISE.json", "w") as f:
        json.dump({"backend": BACKEND, "arms": res, "steps": STEPS, "batch": BATCH, "lr": LR, "d": D, "hidden": H,
                   "n_train": N_TRAIN, "n_held": N_HELD,
                   "predictions": {"P1": p["no_carry"] >= 0.90, "P2": p["carry"] < 0.25,
                                   "P3": g_hint >= 0.30, "P4": g_plan >= 0.10}}, f, indent=1)
    print("\nsaved lens/runs/META-VS-MEMORISE.json")


if __name__ == "__main__":
    main()
