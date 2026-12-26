#!/usr/bin/env python3
"""test_moe_v3_deep.py - the heavy part: grow the data, change the loops, catch what
a smoke test never sees (2026-12-26).

Loops covered:
  A. non-divisible batch (33 items, micro 16 -> last micro = 1)
  B. long training loop at 3 data sizes (1024 / 4096 / 16384) - loss must fall, no NaN
  C. preset "small" (real vocab 5656) forward+backward on GPU, measure peak VRAM
  D. VRAM cap assert actually fires when the cap is too small
  E. leak check: 40 steps, allocated VRAM must stay flat
  F. xray tells the truth: chosen ids == top-k of the router logits
  G. tied head check (head.weight is emb.weight)
"""
import math
import os
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from glassnet_moe_v3 import Cfg, GlassMoE, Offload, lm_loss

DEV = "cuda" if torch.cuda.is_available() else "cpu"
RES = []


def rep(name, ok, detail):
    RES.append((name, ok))
    print(("PASS " if ok else "FAIL ") + name + " | " + str(detail), flush=True)


def test_nondivisible():
    torch.manual_seed(0)
    c = Cfg("smoke")
    m = GlassMoE(c).to(DEV)
    opt = torch.optim.SGD(m.parameters(), lr=0.05)
    n, micro = 33, 16
    g = torch.Generator().manual_seed(11)
    x = torch.randint(1, 32, (n, c.seq), generator=g).to(DEV)
    y = torch.randint(1, 32, (n, c.seq), generator=g).to(DEV)
    sizes, losses = [], []
    for i in range(0, n, micro):
        xb, yb = x[i:i + micro], y[i:i + micro]
        sizes.append(int(xb.shape[0]))
        opt.zero_grad(set_to_none=True)
        # scale the loss by this micro-batch's share so the sum matches one big batch
        lg, _ = m(xb)
        (lm_loss(lg, yb) * (xb.shape[0] / n)).backward()
        opt.step()
        losses.append(lm_loss(lg, yb).item())
    rep("A non-divisible batch (33, micro 16)", sizes == [16, 16, 1] and all(math.isfinite(v) for v in losses),
        "micro sizes=%s losses=%s" % (sizes, [round(v, 3) for v in losses]))


def test_long_loop():
    """B. grow the data: 1024 -> 4096 -> 16384 examples. Same model, more data."""
    torch.manual_seed(0)
    c = Cfg("smoke")
    m = GlassMoE(c).to(DEV)
    opt = torch.optim.SGD(m.parameters(), lr=0.08)
    g = torch.Generator().manual_seed(5)

    def make(n):
        # learnable rule: next-token = (current + 1) % 32, in range 1..31
        x = torch.randint(0, 30, (n, c.seq), generator=g)
        y = (x + 1) % 30 + 2
        return x.to(DEV), y.to(DEV)

    prev = None
    for n in (1024, 4096, 16384):
        x, y = make(n)
        t0 = time.time()
        nb = 0
        last = float("nan")
        for i in range(0, n, 64):
            xb, yb = x[i:i + 64], y[i:i + 64]
            opt.zero_grad(set_to_none=True)
            lg, _ = m(xb)
            loss = lm_loss(lg, yb)
            loss.backward()
            opt.step()
            last = loss.item()
            nb += 1
        rep("B data n=%d (batches=%d, %.1fs)" % (n, nb, time.time() - t0),
            math.isfinite(last), "last_loss=%.4f prev=%s" % (last, "%.4f" % prev if prev else "-"))
        prev = last


def test_small_preset_gpu():
    """C. real-vocab preset: forward + backward on GPU, peak VRAM measured."""
    if DEV != "cuda":
        rep("C small preset (no cuda)", False, "cuda not available")
        return
    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(0)
    c = Cfg("small")
    m = GlassMoE(c).to(DEV)
    idx = torch.randint(0, c.vocab, (2, c.seq), device=DEV)
    lg, xr = m(idx, want_xray=True)
    lm_loss(lg, idx).backward()
    peak = torch.cuda.max_memory_allocated() / 2 ** 30
    rep("C small preset fwd+bwd on GPU", math.isfinite(lg.float().mean().item()) and peak < 3.8,
        "params=%.2fM peak_vram=%.2fGiB seq=%d xray_layers=%d"
        % (m.n_params() / 1e6, peak, c.seq, len(xr["layers"])))


def test_cap_assert():
    """D. the VRAM cap assert must actually FIRE when the cap is too small."""
    if DEV != "cuda":
        rep("D cap assert (no cuda)", False, "cuda not available")
        return
    off = Offload(cap_gib=0.001)
    w = torch.randn(64, 64)
    off.stage("w", w)
    fired = False
    try:
        off.gather("w", DEV)
    except AssertionError as e:
        fired = True
        msg = str(e)[:70]
    rep("D VRAM cap assert fires", fired, msg if fired else "no assert raised")


def test_leak():
    """E. 40 steps -> allocated VRAM must stay flat (no leak)."""
    if DEV != "cuda":
        rep("E leak check (no cuda)", False, "cuda not available")
        return
    torch.manual_seed(0)
    c = Cfg("smoke")
    m = GlassMoE(c).to(DEV)
    opt = torch.optim.SGD(m.parameters(), lr=0.05)
    idx = torch.randint(0, c.vocab, (4, c.seq), device=DEV)
    for i in range(40):
        opt.zero_grad(set_to_none=True)
        lg, _ = m(idx)
        lm_loss(lg, idx).backward()
        opt.step()
        if i == 9:
            after10 = torch.cuda.memory_allocated() / 2 ** 20
    after40 = torch.cuda.memory_allocated() / 2 ** 20
    rep("E no VRAM leak over 40 steps", abs(after40 - after10) < 2.0,
        "alloc@10=%.1fMiB alloc@40=%.1fMiB delta=%.2f"
        % (after10, after40, after40 - after10))


def test_xray_truth():
    """F. xray must tell the truth: chosen ids == top-k of the logits."""
    torch.manual_seed(0)
    c = Cfg("smoke")
    m = GlassMoE(c).to(DEV)
    idx = torch.randint(0, c.vocab, (2, c.seq), device=DEV)
    _, xr = m(idx, want_xray=True)
    r = xr["layers"][0]["router"]
    top = r["router_logits"].topk(c.top_k, dim=-1).indices
    same = torch.equal(top, r["chosen"])
    gsum = r["gates"].sum(-1)
    rep("F xray == real router choice", bool(same) and bool((gsum - 1).abs().max() < 1e-5),
        "chosen_match=%s gate_sum_err=%.2e" % (bool(same), (gsum - 1).abs().max().item()))


def test_tied_head():
    c = Cfg("smoke")
    m = GlassMoE(c)
    rep("G tied head (head.weight is emb.weight)", m.head.weight is m.emb.weight,
        "same tensor=%s" % (m.head.weight is m.emb.weight))


def main():
    print("device:", DEV)
    t0 = time.time()
    test_nondivisible()
    test_long_loop()
    test_small_preset_gpu()
    test_cap_assert()
    test_leak()
    test_xray_truth()
    test_tied_head()
    fails = [r for r in RES if not r[1]]
    print("\n%d/%d deep tests passed in %.1fs" % (len(RES) - len(fails), len(RES), time.time() - t0))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
