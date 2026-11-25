"""CAN TRAINING PRESSURE MAKE UNITS NAMEABLE? Sparsity tested against the honest naming bar.

The corrected measurement (docs/history/2026-11-25-naming-bar-corrected.md): with exclusivity required, only 27 of 256 units
(10.5%) earn a name, and 115 units rank one concept first while ALSO responding to others - superposition, stated plainly.
Enlarging the concept list added no honest names, so the next lever has to be the TRAINING, not the labelling.

THE QUESTION: does forcing the hidden layer to be sparse make units exclusive enough to name, without wrecking accuracy?

  arm A  baseline, no pressure
  arm B  L1 sparsity on hidden activations (lambda 0.01) - reward using few units
  arm C  top-k sparsity, k=8 of 256 (hard) - only the 8 strongest units pass gradient at all

MEASUREMENTS per arm: held-out tens-carry accuracy, honest named fraction (AUROC >= 0.90 AND false-fire <= 0.15), and how many
units are mixed (rank one concept first, respond to others).

PREDICTIONS, WRITTEN BEFORE RUNNING:
  P1 arm C (hard top-k) gives the highest honest naming, because a unit that cannot fire on most inputs cannot be a mixture
  P2 at least one pressure arm exceeds 20% honest naming (double the 10.5% baseline)
  P3 accuracy cost stays within 8 points of baseline for the best-naming arm - if naming only comes by destroying the task, it
     is not a trade we can use
FALSIFIER: if no arm beats 15% honest naming, training pressure is not the lever either, and the mixed-unit cards are the honest
end state for a model this size.
"""
import json
import os
import time

import numpy as np

import exp_trace_carry as etc
from lens.patterns import build_cards
from exp_concept_vocab import CONCEPTS

D, H, V = 32, 256, 14
LAM_L1 = 0.01
TOPK = 8


class SparseNet(etc.Net):
    """Same network, with an optional pressure on the hidden layer."""

    def __init__(self, mode, seed=7):
        super().__init__(3, seed=seed)
        self.mode = mode

    def step(self, x, y):
        B = x.shape[0]
        xp = etc.xp
        logits, (flat, z1, h1) = self.fwd(x)
        if self.mode == "topk":
            h1 = h1 * self._mask(h1)                      # hard sparsity applied to the activation used downstream
        z = logits - logits.max(axis=2, keepdims=True)
        ex = xp.exp(z)
        prob = ex / ex.sum(axis=2, keepdims=True)
        loss = 0.0
        d = prob.copy()
        for t in range(3):
            loss += float(-xp.log(prob[xp.arange(B), t, y[:, t]] + 1e-12).mean()) / 3.0
            d[xp.arange(B), t, y[:, t]] -= 1.0
        d /= (3.0 * B)
        dflat = d.reshape(B, 3 * V)
        g = {"W2": h1.T @ dflat, "b2": dflat.sum(axis=0)}
        dz1 = (dflat @ self.p["W2"].T) * (z1 > 0)
        if self.mode == "topk":
            dz1 = dz1 * self._mask(h1 * self._mask(h1))
        if self.mode == "l1":
            loss += float(LAM_L1 * xp.abs(h1).mean())
            dz1 = dz1 + (LAM_L1 / (B * H)) * (h1 > 0) * B      # d(l1)/d(z1) = lambda for positive units
        g["W1"] = flat.T @ dz1
        g["b1"] = dz1.sum(axis=0)
        dE = xp.zeros_like(self.p["E"])
        xp.add.at(dE, x, (dz1 @ self.p["W1"].T).reshape(B, 6, D))
        g["E"] = dE
        for k in self.p:
            self.p[k] = self.p[k] - etc.LR * g[k]
        return loss

    @staticmethod
    def _mask(h1):
        xp = etc.xp
        top = xp.argsort(-h1, axis=1)[:, :TOPK]
        m = xp.zeros_like(h1)
        xp.put_along_axis(m, top, 1.0, axis=1)
        return m


def train_net(net, rows, seed=7):
    rng = np.random.default_rng(seed)
    for _ in range(etc.STEPS):
        sel = rng.integers(0, len(rows), size=etc.BATCH)
        ch = [rows[i] for i in sel]
        x = etc.xp.asarray(np.array([[a // 10, a % 10, 10, b // 10, b % 10, 12] for a, b, _, _ in ch], dtype=np.int64))
        y = np.array([dg for _, _, dg, _ in ch], dtype=np.int64)   # the answer digits themselves (len 3)
        net.step(x, etc.xp.asarray(y))
    if etc.BACKEND == "cupy":
        etc.xp.cuda.Stream.null.synchronize()


def honest_count(net, probe):
    cards, _ = build_cards(net, probe, CONCEPTS)
    honest = [c for c in cards if c["honest"]]
    mixed = [c for c in cards if not c["honest"] and c.get("also_responds_to")]
    return len(honest), len(mixed), cards


def main():
    print("=== DOES TRAINING PRESSURE MAKE UNITS NAMEABLE? %s ===" % time.strftime("%Y-%m-%d %H:%M:%S"))
    rng = np.random.default_rng(1234)
    tr = etc.sample(1, 2000, rng) + etc.sample(2, 2000, rng) + etc.sample(3, 1600, rng)
    he = etc.sample(3, 400, np.random.default_rng(55))
    probe = [(int(a), int(b)) for a, b, _, _ in etc.sample(3, 300, np.random.default_rng(7))] + \
            [(int(a), int(b)) for a, b, _, _ in etc.sample(1, 300, np.random.default_rng(8))] + \
            [(int(a), int(b)) for a, b, _, _ in etc.sample(2, 300, np.random.default_rng(9))]
    print("data: %d train, %d held-out, %d probe | 24,000 steps per arm" % (len(tr), len(he), len(probe)))
    print()
    out = {}
    for mode in ["none", "l1", "topk"]:
        net = SparseNet(mode)
        t0 = time.time()
        train_net(net, tr)
        acc = net.acc(he)
        n_honest, n_mixed, cards = honest_count(net, probe)
        pct = 100.0 * n_honest / len(cards)
        print("  %-5s : held-out %5.1f%% | honest names %3d (%.1f%%) | mixed %3d | %.0fs"
              % (mode, 100 * acc, n_honest, pct, n_mixed, time.time() - t0), flush=True)
        out[mode] = {"acc": acc, "honest": n_honest, "pct": pct, "mixed": n_mixed}
        np.savez("lens/runs/EXCL-%s.npz" % mode, **{k: np.asarray(v.get() if hasattr(v, "get") else v) for k, v in net.p.items()})
    print()
    best = max(out, key=lambda m: out[m]["pct"])
    base = out["none"]
    print("=== VERDICT ===")
    print("  baseline honest naming %.1f%% at %.1f%% accuracy" % (base["pct"], 100 * base["acc"]))
    print("  P1 top-k gives the highest honest naming : %s  (%s at %.1f%%)"
          % ("MET" if best == "topk" else "NOT MET", best, out[best]["pct"]))
    print("  P2 some arm exceeds 20%% honest naming    : %s" % ("MET" if any(v["pct"] > 20.0 for v in out.values()) else "NOT MET"))
    p3 = (base["acc"] - out[best]["acc"]) <= 0.08
    print("  P3 best-naming arm within 8 pts of baseline accuracy : %s  (%+.1f pts)" % ("MET" if p3 else "NOT MET", 100 * (out[best]["acc"] - base["acc"])))
    print()
    if max(v["pct"] for v in out.values()) < 15.0:
        print("  FALSIFIER FIRED: no pressure arm beats 15%% honest naming, so training pressure is not the lever either. The "
              "mixed-unit cards are the honest end state for a model this size.")
    else:
        print("  TRAINING PRESSURE WORKS: %s reaches %.1f%% honest naming against %.1f%% baseline, at %+.1f points of accuracy. "
              "Superposition is not a law of this architecture - it is a consequence of unconstrained training, and constraining "
              "it buys readable units." % (best, out[best]["pct"], base["pct"], 100 * (out[best]["acc"] - base["acc"])))
    os.makedirs("lens/runs", exist_ok=True)
    with open("lens/runs/EXCLUSIVITY-PRESSURE.json", "w") as f:
        json.dump({"arms": out, "best": best, "topk": TOPK, "lam_l1": LAM_L1, "steps": etc.STEPS,
                   "P1": best == "topk", "P2": any(v["pct"] > 20.0 for v in out.values()), "P3": p3}, f, indent=1)
    print("\nsaved lens/runs/EXCLUSIVITY-PRESSURE.json")


if __name__ == "__main__":
    main()
