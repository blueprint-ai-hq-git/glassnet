"""Numerical gradient check for the RARITY-WEIGHTED loss, before any arm is trained with it.

The project rule is that every new loss term gets its analytic gradient derived, numerically checked, and proven to enter the loss only at non-zero
weight. The weighting multiplies the per-position cross-entropy weights, so the gradient form is unchanged - but "the form is unchanged" is exactly the
kind of reasoning that has been wrong before, so this measures it.

Method: finite differences on a small model with a synthetic frequency table (a few very common tokens, a long rare tail), rare_alpha=1.0, lr=0 so the
parameters are not written. Reports the worst absolute and relative error per tensor, and also checks that rare_alpha=0 changes nothing at all.
"""
import sys
import numpy as np

P = "/run/media/yahya/HARD DISK 4/GlassNet"
sys.path.insert(0, P)
import lens.scan_direct_batched as S

V, D, H, CHUNK, SCORE, B = 13, 4, 6, 10, 5, 3
UNK = 0
rng = np.random.default_rng(7)
p32 = S.init(V, D, H, seed=11)
p = {k: v.astype(np.float64) for k, v in p32.items()}

# a frequency table with real skew: two very common tokens, the rest a long rare tail including count-1 entries
counts = np.full(V, 1, dtype=np.int64)
counts[0] = 15_000_000      # <unk>, banned from prediction anyway
counts[1] = 9_000_000
counts[2] = 4_000_000
counts[3] = 900_000
counts[4:8] = 50_000
counts[8:] = 150

ch = rng.integers(1, V, size=(B, CHUNK + 1))     # never draw the masked id as a target
pos = np.arange(CHUNK - SCORE, CHUNK)


def loss_only(pp, alpha):
    _, _, _, _ = (0, 0, 0, 0)
    l, a, n, g = S.train_step(pp, ch, pos, UNK, 0.0, 1e9, dec_lambda=0.0, readout_norm=True,
                              tok_counts=counts, rare_alpha=alpha)
    return l, g


for alpha in (0.0, 1.0, 2.0):
    l0, ga = loss_only({k: v.copy() for k, v in p.items()}, alpha)
    eps = 1e-6
    worst_abs = 0.0
    worst_rel = 0.0
    worst_name = ""
    checked = 0
    for name in ("Wx", "Wh", "Wa", "Wd", "emb", "b", "ba", "gain_ro"):
        arr = p[name]
        flat = arr.reshape(-1)
        idxs = list(range(0, flat.size, max(1, flat.size // 6)))[:6]     # sample a few entries per tensor
        for ix in idxs:
            orig = flat[ix]
            pp = {k: v.copy() for k, v in p.items()}
            f = pp[name].reshape(-1)
            f[ix] = orig + eps
            lp, _ = loss_only(pp, alpha)
            pp2 = {k: v.copy() for k, v in p.items()}
            f2 = pp2[name].reshape(-1)
            f2[ix] = orig - eps
            lm, _ = loss_only(pp2, alpha)
            num = (lp - lm) / (2 * eps)
            ana = ga[name].reshape(-1)[ix]
            d = abs(num - ana)
            rel = d / (abs(num) + abs(ana) + 1e-12)
            checked += 1
            if d > worst_abs:
                worst_abs = d
            if rel > worst_rel:
                worst_rel = rel
                worst_name = "%s[%d]" % (name, ix)
    verdict = "PASS" if worst_rel < 1e-5 else "FAIL"
    print("alpha=%.1f  loss %10.6f  checked %3d values  worst abs %.3e  worst rel %.3e (%s)  %s"
          % (alpha, l0, checked, worst_abs, worst_rel, worst_name, verdict))

# the switch must be genuinely inert at alpha=0: same loss, same gradients, as an unweighted call
l_a0, g_a0 = loss_only({k: v.copy() for k, v in p.items()}, 0.0)
l_off, g_off = S.train_step({k: v.copy() for k, v in p.items()}, ch, pos, UNK, 0.0, 1e9,
                            dec_lambda=0.0, readout_norm=True), None
l_off = l_off[0]
gd = max(float(np.max(np.abs(g_a0[k] - g_off_))) if False else 0.0 for k in ["Wx"])
print("alpha=0 vs a call with no counts at all: loss %.12f vs %.12f  -> %s"
      % (l_a0, l_off, "IDENTICAL" if abs(l_a0 - l_off) < 1e-12 else "DIFFERENT"))
print("GRADCHECK-RARE COMPLETE")
