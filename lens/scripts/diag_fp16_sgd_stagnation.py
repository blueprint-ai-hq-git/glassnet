#!/usr/bin/env python3
"""CPU-only diagnosis: does SGD lr=1e-4 on fp16 params move weights at all?

Written 2026-12-31 19:46 by the Hermes autopilot wake (game running -> CPU only).
Reads NO GPU, mutates nothing outside lens/runs/MOE-V3B08A-FP16-DIAG.txt.
"""
import os, sys, json
import torch

OUT = "/run/media/yahya/HARD DISK 4/GlassNet/lens/runs/MOE-V3B08A-FP16-DIAG.txt"
CKPT = "/run/media/yahya/HARD DISK 4/GlassNet/lens/runs/roll-MOE-V3B08-A/latest.pt"
lines = []


def p(s):
    lines.append(s)
    print(s)


p("=== fp16 SGD stagnation test (CPU, torch %s) ===" % torch.__version__)
torch.manual_seed(0)

# 1) actual router gate weight scale from the running arm's latest checkpoint
if os.path.exists(CKPT):
    try:
        ck = torch.load(CKPT, map_location="cpu", mmap=True, weights_only=False)
        sd = ck.get("model", ck)
        keys = [k for k in sd.keys() if "router.gate" in k and k.endswith("weight")]
        if keys:
            w = sd[keys[0]]
            wf = w.float()
            p("ckpt router gate example: %s shape=%s dtype=%s" % (keys[0], tuple(w.shape), w.dtype))
            p("  |w| median %.5f  mean %.5f  std %.5f  -> fp16 ULP at |w| median = %.3e"
              % (wf.abs().median(), wf.abs().mean(), wf.std(), float(torch.finfo(torch.float16).eps) *
                 float(2 ** torch.floor(torch.log2(wf.abs().median().clamp_min(1e-8))))))
        del ck, sd
    except Exception as e:
        p("ckpt read failed: %r" % (e,))
else:
    p("ckpt missing at %s" % CKPT)

# 2) direct mechanism: in-place SGD lr=1e-4 on fp16 weights vs grad magnitude
for gscale in (1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0):
    w0 = (torch.randn(200000) * 0.06).to(torch.float16)
    w = w0.clone().requires_grad_(True)
    g = torch.randn(200000) * gscale
    with torch.no_grad():
        w.grad = g.to(torch.float16)
    opt = torch.optim.SGD([w], lr=1e-4)
    opt.step()
    changed = (w.detach() != w0)
    p("lr 1e-4 | grad std %.0e | frac params changed %.4f | max |dw| %.2e"
      % (gscale, changed.float().mean().item(), (w.detach().float() - w0.float()).abs().max().item()))

# 3) same with lr 3e-2
for gscale in (1e-3, 1e-2):
    w0 = (torch.randn(200000) * 0.06).to(torch.float16)
    w = w0.clone().requires_grad_(True)
    with torch.no_grad():
        w.grad = (torch.randn(200000) * gscale).to(torch.float16)
    torch.optim.SGD([w], lr=3e-2).step()
    p("lr 3e-2 | grad std %.0e | frac params changed %.4f"
      % (gscale, (w.detach() != w0).float().mean().item()))

# 4) what does the xray monitor? (context for why gate_std barely moved)
p("")
p("note: resident mode (train_moe_v3.py build_resident_model) stores ALL params in fp16;")
p("SGD does in-place fp16 add -> any |lr*grad| < 0.5*ULP rounds to zero. Offload path has")
p("fp32 masters (--master-fp32) + stochastic_round_to_fp16; resident path has neither.")

open(OUT, "w").write("\n".join(lines) + "\n")
print("wrote", OUT)
