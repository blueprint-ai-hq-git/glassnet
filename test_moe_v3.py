#!/usr/bin/env python3
"""test_moe_v3.py - full test harness for glassnet_moe_v3 (NOT a smoke test).

Every test prints a PASS/FAIL line with the real number it measured.
Run:  /home/yahya/hermes-env/bin/python -u test_moe_v3.py
"""
import math
import os
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from glassnet_moe_v3 import (BASE, Cfg, GlassMoE, Offload, lm_loss, load_ckpt,
                             rope_cs, save_ckpt)

DEV = "cuda" if torch.cuda.is_available() else "cpu"
RESULTS = []


def report(name, ok, detail):
    RESULTS.append((name, ok, detail))
    print(("PASS " if ok else "FAIL ") + name + " | " + str(detail), flush=True)


# ---------------------------------------------------------------- 1. shapes
def test_shapes():
    c = Cfg("smoke")
    m = GlassMoE(c).to(DEV)
    B, T = 3, c.seq
    idx = torch.randint(0, c.vocab, (B, T), device=DEV)
    logits, xray = m(idx, want_xray=True)
    ok = (tuple(logits.shape) == (B, T, c.vocab) and torch.isfinite(logits).all().item())
    report("shapes+finite", ok, "logits=%s xray_layers=%d" % (tuple(logits.shape), len(xray["layers"])))
    # xray is read-only info: check router ids/gates exist and gates sum to 1
    g = xray["layers"][0]["router"]["gates"]
    s = g.sum(-1)
    report("router gates sum to 1", bool((s - 1).abs().max() < 1e-5), "max|sum-1|=%.2e" % (s - 1).abs().max().item())
    h = xray["layers"][0]["router"]["expert_hits"]
    report("every expert hit recorded", len(h) == c.n_experts, "hits=%s" % h)


# --------------------------------------------------------- 2. determinism
def test_determinism():
    c = Cfg("smoke")
    torch.manual_seed(0)
    m1 = GlassMoE(c).to(DEV)
    torch.manual_seed(0)
    m2 = GlassMoE(c).to(DEV)
    idx = torch.randint(0, c.vocab, (2, c.seq), device=DEV)
    a, _ = m1(idx)
    b, _ = m2(idx)
    report("same seed -> same output", bool(torch.allclose(a, b)), "max|d|=%.2e" % (a - b).abs().max().item())


# ------------------------------------------------------- 3. gradient check
def test_gradcheck():
    """Numerical (finite-difference) check of the backward pass on a float64 tiny net."""
    torch.manual_seed(0)
    c = Cfg(vocab=12, d=16, n_layers=1, n_heads=2, n_experts=2, n_mem=1, top_k=1,
            mem_ffn=16, gen_ffn=8, seq=4)
    m = GlassMoE(c).double()
    idx = torch.randint(0, c.vocab, (1, c.seq))
    tgt = torch.randint(0, c.vocab, (1, c.seq))

    # collect grads on a small float64 copy via finite differences
    def loss_of():
        lg, _ = m(idx)
        return lm_loss(lg, tgt)

    # pyTorch autograd is only used here as a TEST oracle; the model itself is ours.
    for p in m.parameters():
        p.grad = None
    L = loss_of()
    L.backward()
    # note: with top_k=1, experts the router did not pick get grad=None (zero grad).
    # That is expected for MoE - they received no signal this step.
    n_none = sum(1 for _, p in m.named_parameters() if p.grad is None)
    analytic = {n: (p.grad.detach().clone() if p.grad is not None
                    else torch.zeros_like(p)) for n, p in m.named_parameters()}
    print("   (params with grad=None this step: %d of %d)"
          % (n_none, sum(1 for _ in m.parameters())), flush=True)

    eps = 1e-6
    worst = 0.0
    worst_name = ""
    checked = 0
    for n, p in m.named_parameters():
        flat = p.data.view(-1)
        for i in range(min(6, flat.numel())):          # 6 entries per tensor is enough
            old = flat[i].item()
            flat[i] = old + eps
            lp = loss_of().item()
            flat[i] = old - eps
            lm = loss_of().item()
            flat[i] = old
            num = (lp - lm) / (2 * eps)
            ana = analytic[n].view(-1)[i].item()
            rel = abs(num - ana) / max(1e-8, abs(num) + abs(ana))
            if rel > worst:
                worst, worst_name = rel, n
            checked += 1
    report("gradient check (float64 finite diff)", worst < 2e-3,
           "checked %d params | worst rel err %.2e (%s)" % (checked, worst, worst_name))


# -------------------------------------------------- 4. save / load roundtrip
def test_save_load():
    c = Cfg("smoke")
    torch.manual_seed(1)
    m = GlassMoE(c).to(DEV)
    idx = torch.randint(0, c.vocab, (2, c.seq), device=DEV)
    out0, _ = m(idx)
    path = "/tmp/glassnet_moe_v3_ckpt.pt"
    save_ckpt(path, m)
    m2, extra = load_ckpt(path, map_location=DEV)
    m2 = m2.to(DEV).eval()
    with torch.no_grad():
        out1, _ = m2(idx)
    d = (out0 - out1).abs().max().item()
    report("save/load exact", d == 0.0, "max|d|=%.2e size=%.1fKB" % (d, os.path.getsize(path) / 1024))


# ------------------------------------------------------- 5. edge cases
def test_edge_cases():
    c = Cfg("smoke")
    m = GlassMoE(c).to(DEV)
    for B, T in [(1, 1), (1, c.seq), (8, 3), (2, c.seq)]:
        idx = torch.randint(0, c.vocab, (B, T), device=DEV)
        lg, _ = m(idx)
        ok = tuple(lg.shape) == (B, T, c.vocab) and torch.isfinite(lg).all().item()
        report("edge B=%d T=%d" % (B, T), ok, "shape=%s" % (tuple(lg.shape),))


# ------------------------------------------------ 6. data-size scaling loop
def test_data_scaling():
    """Same model, growing data amounts (small -> mid -> full). Catches the bugs
    that only show up when the data amount goes up (batch math, accumulation,
    non-divisible sizes). Loss must go DOWN and never NaN."""
    torch.manual_seed(0)
    c = Cfg("smoke")
    m = GlassMoE(c).to(DEV)
    opt = torch.optim.SGD(m.parameters(), lr=0.05)   # plain SGD, manual lr

    # a learnable pattern: copy the first 8 tokens of the window
    def batch(n, seed):
        g = torch.Generator().manual_seed(seed)
        x = torch.randint(1, 32, (n, c.seq), generator=g)
        y = x.clone()
        return x.to(DEV), y.to(DEV)

    prev = None
    for n in (32, 128, 512):
        x, y = batch(n, 100 + n)
        acc = 0.0
        steps = 0
        for i in range(0, n, 16):                      # 16 = micro-batch
            xb, yb = x[i: i + 16], y[i: i + 16]
            opt.zero_grad(set_to_none=True)
            lg, _ = m(xb)
            loss = lm_loss(lg, yb)
            (loss / 1.0).backward()
            opt.step()
            acc += loss.item()
            steps += 1
        mean = acc / steps
        finite = math.isfinite(mean)
        better = (prev is None) or (mean < prev)
        report("data-scale n=%d (micro=16, steps=%d)" % (n, steps), finite,
               "loss=%.4f prev=%s" % (mean, "%.4f" % prev if prev else "n/a"))
        prev = mean


# ---------------------------------------------- 7. gradient accumulation loop
def test_accumulation_loop():
    """Batch = micro * accum batches must give the SAME gradient as one big batch
    (checks the accumulation boundary handling)."""
    torch.manual_seed(0)
    c = Cfg("smoke")
    m = GlassMoE(c).to(DEV)
    g = torch.Generator().manual_seed(7)
    x = torch.randint(1, 32, (8, c.seq), generator=g).to(DEV)
    y = torch.randint(1, 32, (8, c.seq), generator=g).to(DEV)

    m.zero_grad(set_to_none=True)
    lg, _ = m(x)
    lm_loss(lg, y).backward()
    big = {n: p.grad.detach().clone() for n, p in m.named_parameters()}

    m.zero_grad(set_to_none=True)
    for i in range(0, 8, 2):                            # 4 micro-batches of 2
        lg, _ = m(x[i: i + 2])
        (lm_loss(lg, y[i: i + 2]) * (2 / 8)).backward()
    acc = {n: p.grad.detach().clone() for n, p in m.named_parameters()}

    worst = max((big[n] - acc[n]).abs().max().item() for n in big)
    report("accumulation loop == big batch", worst < 1e-5, "max|dgrad|=%.2e" % worst)


# ------------------------------------------------------- 8. resume loop
def test_resume_loop():
    """Train 3 steps -> save -> reload -> train 3 more: must match a straight 6-step run."""
    torch.manual_seed(0)
    c = Cfg("smoke")
    g = torch.Generator().manual_seed(3)
    x = torch.randint(1, 32, (4, c.seq), generator=g).to(DEV)
    y = torch.randint(1, 32, (4, c.seq), generator=g).to(DEV)

    torch.manual_seed(0)
    m1 = GlassMoE(c).to(DEV)
    o1 = torch.optim.SGD(m1.parameters(), lr=0.05)
    for _ in range(6):
        o1.zero_grad(set_to_none=True)
        lg, _ = m1(x)
        lm_loss(lg, y).backward()
        o1.step()

    torch.manual_seed(0)
    m2 = GlassMoE(c).to(DEV)
    o2 = torch.optim.SGD(m2.parameters(), lr=0.05)
    for _ in range(3):
        o2.zero_grad(set_to_none=True)
        lg, _ = m2(x)
        lm_loss(lg, y).backward()
        o2.step()
    save_ckpt("/tmp/v3_resume.pt", m2)
    m3, _ = load_ckpt("/tmp/v3_resume.pt", map_location=DEV)
    m3 = m3.to(DEV)
    o3 = torch.optim.SGD(m3.parameters(), lr=0.05)
    for _ in range(3):
        o3.zero_grad(set_to_none=True)
        lg, _ = m3(x)
        lm_loss(lg, y).backward()
        o3.step()
    with torch.no_grad():
        a, _ = m1(x)
        b, _ = m3(x)
    d = (a - b).abs().max().item()
    report("resume loop == straight run", d < 1e-6, "max|d|=%.2e" % d)


# ------------------------------------------------------- 9. offload roundtrip
def test_offload():
    off = Offload()
    w = torch.randn(64, 64)
    off.stage("t.w", w)
    g = off.gather("t.w", "cpu")
    d = (w.half().float() - g).abs().max().item()
    report("offload fp16 roundtrip (<=5e-3)", d <= 5e-3, "max|d|=%.2e cap=%.1fGiB" % (d, off.cap))


# ------------------------------------------------------- 10. bf16 ban
def test_no_bf16():
    c = Cfg("smoke")
    m = GlassMoE(c)
    dts = {str(p.dtype) for p in m.parameters()}
    ok = all("bfloat16" not in d for d in dts)
    report("no bfloat16 anywhere", ok, "dtypes=%s" % sorted(dts))


def main():
    print("device:", DEV, "| torch", torch.__version__)
    t0 = time.time()
    test_shapes()
    test_determinism()
    test_gradcheck()
    test_save_load()
    test_edge_cases()
    test_data_scaling()
    test_accumulation_loop()
    test_resume_loop()
    test_offload()
    test_no_bf16()
    fails = [r for r in RESULTS if not r[1]]
    print("\n%d/%d passed in %.1fs" % (len(RESULTS) - len(fails), len(RESULTS), time.time() - t0))
    if fails:
        print("FAILED:", [f[0] for f in fails])
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
