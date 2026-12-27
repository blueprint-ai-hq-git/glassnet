"""Verify the 2026-12-27 AdamW-moments checkpoint fix (train_pool.py lines 146-158 / 260-268)
BEFORE the arm is restarted to activate it.

Replays train_pool's exact save/load code against the real AdamW32 class:
  A  = uninterrupted 10 steps  (control)
  B  = 5 steps, save (m,v in bf16 cpu), restore into a fresh optimizer, 5 more steps
  C  = same as B but with the OLD behaviour (no moments restored) = what a resume did before

BAR (written before the run): B must track A to a max relative parameter diff < 1e-3;
C is reported for scale, no bar.
"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, os.path.dirname(HERE))
from distill_b08_session_v2 import AdamW32  # noqa: E402


def make_params(seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    return [torch.randn(n, generator=g).to("cuda") for n in (4096, 1024, 256)]


def grads(params, step):
    g = torch.Generator(device="cpu").manual_seed(1000 + step)
    for p in params:
        p.grad = (torch.randn(p.numel(), generator=g).view_as(p) * 0.01).to("cuda")


def save_like_train_pool(opt, path):
    torch.save({"opt": {"t": opt.t,
                        "m": [x.detach().to(torch.bfloat16).cpu() for x in opt.m],
                        "v": [x.detach().to(torch.bfloat16).cpu() for x in opt.v]},
                "params": [p.detach().clone().cpu() for p in opt.p]}, path)


def restore_like_train_pool(opt, path, restore_moments=True):
    ckr = torch.load(path, map_location="cpu", weights_only=False)
    for p, q in zip(opt.p, ckr["params"]):
        p.data.copy_(q.to(p.device))
    _o = ckr.get("opt", {}) or {}
    opt.t = _o.get("t", opt.t)
    _m, _v = _o.get("m"), _o.get("v")
    if restore_moments and _m and _v and len(_m) == len(opt.m) and all(
            s.shape == x.shape for s, x in zip(_m, opt.m)):
        opt.m = [s.float().to(x.device) for s, x in zip(_m, opt.m)]
        opt.v = [s.float().to(x.device) for s, x in zip(_v, opt.v)]
        return True
    return False


def rel_err(a, b):
    num = max(float((x - y).abs().max()) for x, y in zip(a, b))
    den = max(float(x.abs().max()) for x in a)
    return num / den


def main():
    LR = 3e-5
    tmp = "/home/yahya/.hermes/cache/scratch/moments_rt.pt"

    # A: uninterrupted
    pa = make_params()
    oa = AdamW32(pa, lr=LR)
    for s in range(10):
        grads(pa, s)
        oa.step()
        oa.zero_grad(set_to_none=True)

    # B: interrupted at 5, restored WITH moments
    pb = make_params()
    ob = AdamW32(pb, lr=LR)
    for s in range(5):
        grads(pb, s)
        ob.step()
        ob.zero_grad(set_to_none=True)
    save_like_train_pool(ob, tmp)
    size = os.path.getsize(tmp)
    pb2 = make_params()
    ob2 = AdamW32(pb2, lr=LR)
    ok_b = restore_like_train_pool(ob2, tmp, restore_moments=True)
    for s in range(5, 10):
        grads(pb2, s)
        ob2.step()
        ob2.zero_grad(set_to_none=True)

    # C: interrupted at 5, restored WITHOUT moments (the pre-fix behaviour)
    pc = make_params()
    oc = AdamW32(pc, lr=LR)
    for s in range(5):
        grads(pc, s)
        oc.step()
        oc.zero_grad(set_to_none=True)
    pc2 = make_params()
    oc2 = AdamW32(pc2, lr=LR)
    ok_c = restore_like_train_pool(oc2, tmp, restore_moments=False)
    for s in range(5, 10):
        grads(pc2, s)
        oc2.step()
        oc2.zero_grad(set_to_none=True)

    # bf16 rounding error of the stored moments
    qerr_m = max(float((x.float() - x.float().to(torch.bfloat16).float()).abs().max())
                 for x in ob.m)
    mscale = max(float(x.abs().max()) for x in ob.m)
    qerr_v = max(float((x.float() - x.float().to(torch.bfloat16).float()).abs().max())
                 for x in oc.v)
    vscale = max(float(x.abs().max()) for x in oc.v)

    e_b = rel_err(pa, pb2)
    e_c = rel_err(pa, pc2)
    print("ckpt bytes            %d" % size)
    print("B restored moments    %s  t=%d (A t=%d)" % (ok_b, ob2.t, oa.t))
    print("C restored moments    %s" % ok_c)
    print("bf16 moment round-trip rel err: m %.3e (max |m| %.3e)  v %.3e (max |v| %.3e)"
          % (qerr_m / mscale, mscale, qerr_v / vscale, vscale))
    print("max |param| diff A vs B (moments restored)    %.3e  rel %.3e" % (
        max(float((x - y).abs().max()) for x, y in zip(pa, pb2)), e_b))
    print("max |param| diff A vs C (moments DROPPED)     %.3e  rel %.3e" % (
        max(float((x - y).abs().max()) for x, y in zip(pa, pc2)), e_c))
    print("RESULT: %s (bar: B rel diff < 1e-3)" % ("PASS" if e_b < 1e-3 else "FAIL"))


if __name__ == "__main__":
    main()
