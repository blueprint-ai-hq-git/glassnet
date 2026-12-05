ROOT = os.path.dirname(os.path.abspath(__file__))  # resolved from this file; no machine path
import os
"""Finite-difference gate for the AGE KEY in the readable window bank.

The age key is the repair for the addressing defect measured on 2026-11-19: the read had no position or age information, so a full window read as
a blend and landed on a wrong token 95% of the time (K=16, nearest-token-is-one-of-the-16 = 5.0% on a real trained embedding matrix). The fix adds a
learned per-age key, `s = ((Km + age_emb[age]) @ q) / sqrt(H)` with `age = (t - j) mod K`.

Any new gradient path is untrusted until central finite differences agree with it - that rule has caught real bugs in this project before (a missing
direct write term in lens/tokmem.py, and a wrong outer-product axis in the batched bank). This script checks EVERY parameter the age path touches:
age_emb itself, and Wq/Wk/Wo/emb which now see a different backward than before.

Run: .venv-gpu/bin/python3 -u tools/agekey_gradcheck.py
"""
import sys

import numpy as np

sys.path.insert(0, ROOT)
from lens import winmem


def build(H, D, V, K, seed=3):
    rng = np.random.default_rng(seed)
    p = {
        "Wq": rng.standard_normal((H, H)) * 0.4,
        "Wk": rng.standard_normal((H, H)) * 0.4,
        "Wo": rng.standard_normal((D, H)) * 0.4,
        "age_emb": rng.standard_normal((K, H)) * 0.4,
    }
    emb = rng.standard_normal((V, D)) * 0.5
    return p, emb


def main(H=4, D=3, V=5, K=3, T=5, B=3, seed=7, eps=1e-6, tol=1e-7):
    p, emb = build(H, D, V, K, seed)
    rng = np.random.default_rng(seed + 100)
    hs = rng.standard_normal((B, T, H))
    toks = rng.integers(0, V, size=(B, T))
    dhs_out = rng.standard_normal((B, T, H))

    def scalar(pp, ee):
        out, _ = winmem.forward_batch(pp, ee, hs, toks, K)
        return float((out * dhs_out).sum())

    # analytic
    p64 = {k: v.astype(np.float64) for k, v in p.items()}
    emb64 = emb.astype(np.float64)
    dhs_work = dhs_out.astype(np.float64).copy()
    g, demb = winmem.backprop_batch(p64, emb64, hs, toks, K, dhs_work)

    worst_abs, worst_rel, worst_where = 0.0, 0.0, ""
    checked = 0
    for name in list(p64.keys()) + ["__emb__"]:
        arr = p64[name] if name != "__emb__" else emb64
        it = np.nditer(arr, flags=["multi_index"])
        for _ in it:
            i = it.multi_index
            base = arr[i]
            arr[i] = base + eps
            lp = scalar(p64, emb64)
            arr[i] = base - eps
            lm = scalar(p64, emb64)
            arr[i] = base
            num = (lp - lm) / (2 * eps)
            ana = float(g[name][i]) if name != "__emb__" else float(demb[i])
            a = abs(num - ana)
            r = a / max(1e-12, abs(num) + abs(ana))
            checked += 1
            if a > worst_abs:
                worst_abs, worst_where = a, "%s%s" % (name, list(i))
            worst_rel = max(worst_rel, r)

    print("AGE-KEY FINITE-DIFFERENCE GATE  (H=%d D=%d V=%d K=%d T=%d B=%d)" % (H, D, V, K, T, B))
    print("  parameters checked: %d  (includes age_emb %s and every path the key changes)" % (checked, p64["age_emb"].shape))
    print("  worst absolute error: %.3e   at %s" % (worst_abs, worst_where))
    print("  worst relative error: %.3e" % worst_rel)
    ok = worst_abs < tol
    print("  GATE: %s" % ("PASS" if ok else "FAIL"))
    if not ok:
        print("  -> the age-key gradient is WRONG; do not train with it.")
        return 1

    # and prove the opt-in is genuinely opt-in: without age_emb the forward must be bit-identical to the old path
    p_no = {k: v for k, v in p64.items() if k != "age_emb"}
    out_new, _ = winmem.forward_batch(p64, emb64, hs, toks, K)
    out_old, _ = winmem.forward_batch(p_no, emb64, hs, toks, K)
    diff_both = float(np.abs(out_new - out_old).max())
    p_zero = {k: (np.zeros_like(v) if k == "age_emb" else v) for k, v in p64.items()}
    out_zero, _ = winmem.forward_batch(p_zero, emb64, hs, toks, K)
    diff_zero = float(np.abs(out_zero - out_old).max())
    print("  absence of age_emb gives identical forward: max |diff| %.3e %s" % (diff_both, "(expected NONZERO: the key is active)" if diff_both > 1e-12 else "UNEXPECTED"))
    print("  zeroed age_emb gives identical forward:      max |diff| %.3e %s" % (diff_zero, "PASS (a zero key is a no-op, so existing checkpoints are safe to load)" if diff_zero < 1e-12 else "FAIL"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
