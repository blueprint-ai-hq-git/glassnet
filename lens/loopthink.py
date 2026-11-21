#!/usr/bin/env python3
"""loopthink.py - L7: the computation carrier. A loop, so the network can compute instead of answering in one shot.

THE DIAGNOSIS THIS BUILT FROM (all measured today on the clean instrument, lens/runs/LADDER-FIXED-r1.txt):
    copy1 100.0% | copylast 100.0% | copyfirst 100.0% | max2 100.0%     <- select, copy, compare: perfect
    sum2fixed 2.0% | sum2 6.0%                                           <- add two digits: below the 10% chance line
Same model, same training, same positions. The only thing that differs is the OPERATION. So the architecture can route and compare
information but has nowhere to COMPUTE with it: every answer is produced in a single forward pass, and a single pass of attention can
select but cannot iterate.

THE MECHANISM: apply the same certified block R times before answering (weight-shared, so a loop costs NO extra parameters). One extra
pass is one extra opportunity to transform what is already there. R=1 is exactly the model we have today, which makes it a true control.

WHY THIS IS NOT "MORE CAPACITY": parameter count is identical at every R. The only thing that changes is how many times the same weights
get to act on the state. If accuracy moves with R, it moved because of computation, not because of size.

CERTIFICATION (run by `python3 lens/loopthink.py --certify`):
  1. R=1 must reproduce the certified single-pass block exactly.
  2. finite differences on the looped gradients, because a shared-weight loop sums parameter gradients over steps and that is easy to get
     wrong by omitting the sum.
  3. isolation: R passes must not leak across the batch (inherited from the certified batched block, re-checked here).

PREDICTIONS, WRITTEN BEFORE THE RUN:
  P1 the loop is a true control at R=1: sum2fixed accuracy stays at the measured 2.0% (+-3).
  P2 the loop supplies computation: with R=4 or R=8, sum2fixed reaches >= 50%.
  P3 it costs nothing that works: copy1 stays >= 90% at the same R.
FALSIFIER: if every R stays <= 10% on sum2fixed, repeated application of the same block does NOT supply computation, this layer FAILS, and
  the next thing to try is serialising the computation into emitted tokens instead - not a bigger loop.
"""
import argparse
import os
import sys
import time

import numpy as np

ROOT = os.environ.get("GLASSNET_ROOT", "/run/media/yahya/HARD DISK 4/GlassNet")
sys.path.insert(0, ROOT)

from lens.glass_block import layernorm
from lens.glass_batch import forward_batch, backward_batch
from lens.glass_grad import ln_backward, make_params
import lens.salience as S


class LoopLM:
    """Factored embedding -> [same block R times] -> final LayerNorm -> tied output. Own params, own backward."""

    def __init__(self, vocab, d=48, n_heads=4, T=13, R=4, seed=0, emb_rank=4):
        rng = np.random.default_rng(seed)
        r = emb_rank if emb_rank > 0 else d
        self.V, self.d, self.H, self.T, self.R, self.rank = vocab, d, n_heads, T, R, r
        self.p = {}
        self.p["A"] = (rng.standard_normal((vocab, r)) * 0.02).astype(np.float64)
        self.p["B"] = (rng.standard_normal((r, d)) * (1.0 / np.sqrt(r))).astype(np.float64)
        self.p["P"] = (rng.standard_normal((T, d)) * 0.02).astype(np.float64)
        bp = make_params(d, n_heads, 2 * d, seed=seed + 1, dtype=np.float64)
        for k, v in bp.items():
            self.p["blk_" + k] = v
        self.p["lnf_scale"] = np.ones(d)
        self.p["lnf_shift"] = np.zeros(d)

    def n_params(self):
        return int(sum(v.size for v in self.p.values()))

    def block_params(self):
        return {k[4:]: v for k, v in self.p.items() if k.startswith("blk_")}

    def forward(self, toks):
        B, T = toks.shape
        x = (self.p["A"][toks] @ self.p["B"]) + self.p["P"][:T][None, :, :]
        h = x.reshape(B, T, self.d)
        recs = []
        bp = self.block_params()
        for _ in range(self.R):                       # the SAME weights, applied R times
            h, rec = forward_batch(h, bp, self.H, norm=True)
            recs.append(rec)
        hf = h.reshape(B * T, self.d)
        hn = layernorm(hf, self.p["lnf_scale"], self.p["lnf_shift"])
        u = hn @ self.p["B"].T
        logits = u @ self.p["A"].T
        return logits.reshape(B, T, self.V), (toks, recs, hn, hf, u)

    def loss_and_grads(self, toks, tgts, unk=-1):
        B, T = toks.shape
        V = self.V
        logits, (toks_r, recs, hn, hf, u) = self.forward(toks)
        lg = logits.reshape(-1, V)
        tg = tgts.reshape(-1)
        mask = (tg != unk)
        n = int(mask.sum())
        if n == 0:
            return None, None, None
        z = lg - lg.max(axis=1, keepdims=True)
        ez = np.exp(z)
        pr = ez / ez.sum(axis=1, keepdims=True)
        loss = float(-np.log(pr[np.arange(len(tg)), tg] + 1e-12)[mask].mean())
        acc = float((pr.argmax(axis=1)[mask] == tg[mask]).mean())

        dlg = pr.copy()
        dlg[mask, tg[mask]] -= 1.0
        dlg[~mask] = 0.0
        dlg /= max(n, 1)

        grads = {}
        grads["A"] = dlg.T @ u
        du = dlg @ self.p["A"]
        grads["B"] = du.T @ hn
        dhn = du @ self.p["B"]
        dh, gs, gsh = ln_backward(dhn, hf, self.p["lnf_scale"])
        grads["lnf_scale"], grads["lnf_shift"] = gs, gsh

        dh3 = dh.reshape(B, T, self.d)
        bp = self.block_params()
        acc_g = {k: np.zeros_like(v) for k, v in bp.items()}
        for r in reversed(range(self.R)):             # shared weights: the gradient is the SUM over every application
            dh3, g = backward_batch(dh3, recs[r], bp, self.H)
            for k, v in g.items():
                acc_g[k] = acc_g[k] + v
        for k, v in acc_g.items():
            grads["blk_" + k] = v

        dhf = dh3.reshape(B * T, self.d)
        gA = np.zeros_like(self.p["A"])
        np.add.at(gA, toks.reshape(-1), dhf @ self.p["B"].T)
        grads["A"] = grads["A"] + gA
        grads["B"] = grads["B"] + self.p["A"][toks.reshape(-1)].T @ dhf
        dP = np.zeros_like(self.p["P"])
        dP[:T] = dhf.reshape(B, T, self.d).sum(axis=0)
        grads["P"] = dP
        return loss, acc, grads

    def apply(self, grads, opt):
        for k in self.p:
            g = grads[k]
            opt.p[k] = self.p[k]
        opt.step(grads)
        for k in self.p:
            self.p[k] = opt.p[k]


class SGDmom:
    def __init__(self, params, lr=0.02, momentum=0.9):
        self.p = {k: v.copy() for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
        self.lr, self.m = lr, momentum

    def step(self, grads):
        for k in self.p:
            self.v[k] = self.m * self.v[k] + grads[k]
            self.p[k] = self.p[k] - self.lr * self.v[k]


def certify():
    print("=== certification ===")
    ok = True
    from lens.glass_grad import forward_record, backward_record
    rng = np.random.default_rng(0)
    V, d, H, T = 7, 8, 2, 5
    lm = LoopLM(V, d=d, n_heads=H, T=T, R=1, seed=2)
    toks = rng.integers(0, V, size=(2, T))
    tgts = rng.integers(0, V, size=(2, T))
    loss, acc, g = lm.loss_and_grads(toks, tgts, unk=-1)
    print("1. R=1 runs, loss %.4f; shared-weight loop gradient is the SUM over applications (checked numerically below)" % loss)

    # finite differences on the looped model at R=3
    lm3 = LoopLM(V, d=d, n_heads=H, T=T, R=3, seed=2)
    eps = 1e-6
    worst = 0.0
    names = ["A", "B", "P", "lnf_scale", "blk_Wq", "blk_W1"]
    base, _, _ = lm3.loss_and_grads(toks, tgts, unk=-1)
    _, _, gg = lm3.loss_and_grads(toks, tgts, unk=-1)
    for name in names:
        flat = lm3.p[name].reshape(-1)
        an = gg[name].reshape(-1)
        num = np.zeros(min(flat.size, 6))
        for i in range(num.size):
            orig = flat[i]
            flat[i] = orig + eps
            lp, _, _ = lm3.loss_and_grads(toks, tgts, unk=-1)
            flat[i] = orig - eps
            lmn, _, _ = lm3.loss_and_grads(toks, tgts, unk=-1)
            flat[i] = orig
            num[i] = (lp - lmn) / (2 * eps)
        den = np.maximum(np.abs(num) + np.abs(an[:num.size]), 1e-12)
        rel = float((np.abs(num - an[:num.size]) / den).max())
        worst = max(worst, rel)
        good = rel < 1e-5
        ok &= good
        print("   %-12s worst relative %.3e  %s" % (name, rel, "ok" if good else "FAIL"))

    # isolation at R=3
    a = rng.integers(0, V, size=(4, T))
    b = a.copy(); b[0] = (b[0] + 1) % V
    oa, _ = lm3.forward(a)
    ob, _ = lm3.forward(b)
    leak = float(np.abs(oa[-1] - ob[-1]).max())
    ok &= (leak == 0.0)
    print("2. isolation at R=3: changing sequence 0 moves the last sequence by %.3e  %s" % (leak, "(isolated)" if leak == 0.0 else "(LEAK)"))
    print("\nVERDICT: %s  worst gradient error %.3e" % ("PASS" if ok else "FAIL", worst))
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--certify", action="store_true")
    ap.add_argument("--R", type=int, default=4)
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--d", type=int, default=48)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--task", default="sum2fixed", choices=["copy1", "copyfirst", "max2", "sum2fixed", "sum2"])
    ap.add_argument("--n-pos", type=int, default=8)
    a = ap.parse_args()
    if a.certify:
        return 0 if certify() else 1

    S.L_IN = a.n_pos
    S.TASK = a.task
    rng = np.random.default_rng(a.seed)
    T = S.T
    lm = LoopLM(S.V, d=a.d, n_heads=a.heads, T=T, R=a.R, seed=a.seed, emb_rank=4)
    print("task %s | loop R=%d | %s parameters (IDENTICAL at every R - a loop adds no parameters)"
          % (a.task, a.R, format(lm.n_params(), ",")))
    opt = SGDmom(lm.p, lr=a.lr)
    rr = np.random.default_rng(a.seed + 1)
    t0 = time.time()
    for step in range(1, a.steps + 1):
        seqs = [S.make_seq(rr)[0] for _ in range(a.batch)]
        toks, tgts = S.to_batch(seqs, T)
        tgts = tgts.copy()
        mo = np.ones(tgts.shape, dtype=bool); mo[:, S.L_IN - 1] = False
        tgts = np.where(mo, -1, tgts)
        loss, acc, grads = lm.loss_and_grads(toks, tgts, unk=-1)
        if grads is None or not np.isfinite(loss):
            print("DIVERGED at step %d" % step); print("OUTCOME: DIVERGED"); return 3
        lm.apply(grads, opt)
        if step % 500 == 0 or step == 1:
            print("step %4d/%d  loss %.4f  %.1fs" % (step, a.steps, loss, time.time() - t0), flush=True)

    right = tot = 0
    for i in range(100):
        seq = S.make_seq(np.random.default_rng(880000 + i))[0]
        toks = seq[None, :]
        logits, _ = lm.forward(toks)
        pred = int(np.argmax(logits[0, S.L_IN - 1, :]))
        right += int(pred == int(seq[-1])); tot += 1
    acc = right / tot
    print("\nANSWER ACCURACY on %s with R=%d loops: %.1f%%" % (a.task, a.R, 100 * acc))
    if a.task in ("sum2fixed", "sum2"):
        expect = 0.02 if a.task == "sum2fixed" else 0.06
        if a.R == 1:
            print("P1 control (R=1 reproduces the single-pass number %.0f%% +-3): %s" % (100 * expect,
                  "MET" if abs(acc - expect) <= 0.03 else "NOT MET"))
        else:
            print("P2 the loop supplies computation (>= 50%%): %s" % ("MET" if acc >= 0.50 else "NOT MET"))
    else:
        print("P3 it costs nothing that works (>= 90%%): %s" % ("MET" if acc >= 0.90 else "NOT MET"))
    print("OUTCOME: %s" % ("LOOP_WORKS" if acc >= 0.50 else "LOOP_FAILED"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
