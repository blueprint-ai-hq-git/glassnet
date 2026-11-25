"""CAN THE MODEL LEARN TO PUT A CARRY WHERE IT NEVER SAW ONE? Trace slot vs direct answer.

The memorisation-lock run (lens/runs/META-VS-MEMORISE.out) showed the failure was an OUTPUT problem, not an information
problem: every training answer began with 0, so that column was constant and carried no gradient. Handing the model the carry
flag as INPUT changed nothing (0.0% on unseen carry cases) because it had nowhere to put the result.

THE FIX BEING TESTED: give the carry its own OUTPUT slot. The model must write the carry digit FIRST, then the answer digits.
The varying thing becomes an output the model produces, not an input it is told.

  arm A  direct : predict [hundreds, tens, units]                    3 output slots
  arm B  trace  : predict [carry_out, hundreds, tens, units]          4 output slots, carry first

TRAINING SET (identical for both arms): additions with no carry (23+41=64) and additions whose ONLY carry is in the units
column (47+15=62). NOTHING with a tens-column carry is ever trained on.

THE TEST: additions whose carry happens in the TENS column, e.g. 60+50=110, 47+85=132 - a position never seen carrying.
That is the mechanism in an unseen place, and it is exactly the case that scored 0.0%.

PREDICTIONS, WRITTEN BEFORE RUNNING:
  P1  both arms reach >=90% on held-out trained-classes (no-carry and units-carry) - a sanity check that both learned
  P2  arm A scores below 10% on the tens-carry test - the lock persists for a direct answer
  P3  arm B beats arm A on the tens-carry test by at least 15 points - an explicit slot lets the mechanism move
FALSIFIER: if arm B is also below 10%, trace supervision does not transfer the mechanism at this scale, and the honest
conclusion is that this architecture cannot compose columns at all.
"""
import os
import time
import numpy as np

try:
    import cupy as xp
    BACKEND = "cupy"
except Exception:
    xp = np
    BACKEND = "numpy"

V, D, H = 14, 32, 256
STEPS, BATCH, LR, SEED = 24000, 64, 0.05, 7
N_TRAIN, N_TEST = 4000, 500


def klass(a, b):
    """1 no carry | 2 units carry only | 3 tens carry"""
    u = (a % 10 + b % 10) >= 10
    t = (a // 10 + b // 10 + (1 if u else 0)) >= 10
    if t:
        return 3
    if u:
        return 2
    return 1


def sample(k, n, rng):
    out = []
    guard = 0
    while len(out) < n and guard < n * 400:
        guard += 1
        a, b = int(rng.integers(0, 100)), int(rng.integers(0, 100))
        if klass(a, b) != k:
            continue
        r = a + b
        out.append((a, b, [(r // 100) % 10, (r // 10) % 10, r % 10], (r // 100) % 10))
    if len(out) < n:
        raise RuntimeError("could not sample class %d: got %d of %d" % (k, len(out), n))
    return out


class Net:
    def __init__(self, nout, seed=SEED):
        self.nout, self.nin = nout, 6
        r = np.random.default_rng(seed)
        self.p = {
            "E": xp.asarray(r.standard_normal((V, D)) * 0.1, dtype=xp.float32),
            "W1": xp.asarray(r.standard_normal((6 * D, H)) * (2.0 / (6 * D)) ** 0.5, dtype=xp.float32),
            "b1": xp.zeros(H, dtype=xp.float32),
            "W2": xp.asarray(r.standard_normal((H, nout * V)) * (2.0 / H) ** 0.5, dtype=xp.float32),
            "b2": xp.zeros(nout * V, dtype=xp.float32),
        }

    def fwd(self, x):
        B = x.shape[0]
        flat = self.p["E"][x].reshape(B, 6 * D)
        z1 = flat @ self.p["W1"] + self.p["b1"]
        h1 = xp.maximum(z1, 0)
        return (h1 @ self.p["W2"] + self.p["b2"]).reshape(B, self.nout, V), (flat, z1, h1)

    def step(self, x, y):
        B = x.shape[0]
        logits, (flat, z1, h1) = self.fwd(x)
        z = logits - logits.max(axis=2, keepdims=True)
        ex = xp.exp(z)
        prob = ex / ex.sum(axis=2, keepdims=True)
        loss = 0.0
        d = prob.copy()
        for t in range(self.nout):
            loss += float(-xp.log(prob[xp.arange(B), t, y[:, t]] + 1e-12).mean()) / self.nout
            d[xp.arange(B), t, y[:, t]] -= 1.0
        d /= (self.nout * B)
        dflat = d.reshape(B, self.nout * V)
        g = {"W2": h1.T @ dflat, "b2": dflat.sum(axis=0)}
        dz1 = (dflat @ self.p["W2"].T) * (z1 > 0)
        g["W1"] = flat.T @ dz1
        g["b1"] = dz1.sum(axis=0)
        dE = xp.zeros_like(self.p["E"])
        xp.add.at(dE, x, (dz1 @ self.p["W1"].T).reshape(B, 6, D))
        g["E"] = dE
        for k in self.p:
            self.p[k] = self.p[k] - LR * g[k]
        return loss

    def acc(self, rows, batch=250):
        ok = 0
        for i in range(0, len(rows), batch):
            ch = rows[i:i + batch]
            x = xp.asarray(np.array([[a // 10, a % 10, 10, b // 10, b % 10, 12] for a, b, _, _ in ch], dtype=np.int64))
            y = np.array([([c] + dg) if self.nout == 4 else dg for _, _, dg, c in ch], dtype=np.int64)
            logits, _ = self.fwd(x)
            ok += int((logits.argmax(axis=2) == xp.asarray(y)).all(axis=1).sum())
        return ok / len(rows)


def train(net, rows, seed=SEED):
    rng = np.random.default_rng(seed)
    for _ in range(STEPS):
        sel = rng.integers(0, len(rows), size=BATCH)
        ch = [rows[i] for i in sel]
        x = xp.asarray(np.array([[a // 10, a % 10, 10, b // 10, b % 10, 12] for a, b, _, _ in ch], dtype=np.int64))
        if net.nout == 4:
            y = np.array([([c] + dg) for _, _, dg, c in ch], dtype=np.int64)
        else:
            y = np.array([dg for _, _, dg, _ in ch], dtype=np.int64)
        net.step(x, y)
    if BACKEND == "cupy":
        xp.cuda.Stream.null.synchronize()


def main():
    print("=== TRACE SLOT vs DIRECT ANSWER: can a carry move to a column it never appeared in? %s ==="
          % time.strftime("%Y-%m-%d %H:%M:%S"))
    rng = np.random.default_rng(1234)
    tr = sample(1, N_TRAIN // 2, rng) + sample(2, N_TRAIN // 2, rng)
    he1, he2 = sample(1, N_TEST, rng), sample(2, N_TEST, rng)
    he3 = sample(3, N_TEST, rng)
    print("train %d pairs = class1 no-carry + class2 units-carry | test %d + %d trained classes, %d UNSEEN tens-carry"
          % (len(tr), len(he1), len(he2), len(he3)))
    print("examples held: no-carry 23+41=64 | units-carry 47+15=62 | UNSEEN tens-carry 60+50=110, 47+85=132")
    print()
    res = {}
    for name, nout in [("direct", 3), ("trace", 4)]:
        net = Net(nout)
        t0 = time.time()
        train(net, tr)
        a1, a2, a3 = net.acc(he1), net.acc(he2), net.acc(he3)
        print("  %-7s no-carry %5.1f%%  units-carry %5.1f%%  TENS-CARRY UNSEEN %5.1f%%   %.0fs"
              % (name, 100 * a1, 100 * a2, 100 * a3, time.time() - t0), flush=True)
        res[name] = {"no_carry": a1, "units_carry": a2, "tens_carry_unseen": a3}
    print()
    p1 = min(res["direct"]["no_carry"], res["direct"]["units_carry"],
             res["trace"]["no_carry"], res["trace"]["units_carry"]) >= 0.90
    p2 = res["direct"]["tens_carry_unseen"] < 0.10
    gain = res["trace"]["tens_carry_unseen"] - res["direct"]["tens_carry_unseen"]
    p3 = gain >= 0.15
    print("=== VERDICT ===")
    print("  P1 both arms >=90%% on trained classes   : %s" % ("MET" if p1 else "NOT MET"))
    print("  P2 direct arm <10%% on unseen tens-carry : %s  (%.1f%%)" % ("MET" if p2 else "NOT MET", 100 * res["direct"]["tens_carry_unseen"]))
    print("  P3 trace beats direct by >=15 pts       : %s  (%+.1f pts)" % ("MET" if p3 else "NOT MET", 100 * gain))
    print()
    if res["trace"]["tens_carry_unseen"] < 0.10:
        print("  FALSIFIER FIRED: an explicit output slot does not move the mechanism either. At this scale and budget this")
        print("  architecture cannot compose columns - the honest conclusion is that the trace idea needs a bigger model, a")
        print("  longer budget, or a real procedure, not another wording of the same experiment.")
    else:
        print("  A dedicated output slot lets the carry MOVE: %.1f%% on a column that never carried in training, against %.1f%% "
              "for the direct answer. Writing the intermediate step is worth %+.1f points on unseen positions."
              % (100 * res["trace"]["tens_carry_unseen"], 100 * res["direct"]["tens_carry_unseen"], 100 * gain))
    os.makedirs("lens/runs", exist_ok=True)
    import json
    with open("lens/runs/TRACE-CARRY.json", "w") as f:
        json.dump({"backend": BACKEND, "arms": res, "steps": STEPS, "batch": BATCH, "lr": LR, "n_train": len(tr),
                   "n_test": N_TEST, "predictions": {"P1": p1, "P2": p2, "P3": p3}}, f, indent=1)
    print("\nsaved lens/runs/TRACE-CARRY.json")


if __name__ == "__main__":
    main()
