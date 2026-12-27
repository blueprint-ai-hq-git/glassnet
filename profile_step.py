"""profile_step.py - where does a training step actually spend its time (100M, cuda)?

Measures wall time for: embed+blocks (forward), loss+backward, optimizer step,
and the local-vs-global blocks. Read-only: nothing saved.
"""
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from glassnet_ctx import GlassNetCtx
from glass_layer import DEV
from distill_b08_session_v2 import AdamW32

B, T = int(os.environ.get("PB", "4")), 512
torch.manual_seed(0)
m = GlassNetCtx(5656, "100M").to(DEV).train()
opt = AdamW32(list(m.parameters()), lr=1e-4, cpu_states=False)
x = torch.randint(0, 5533, (B, T), device=DEV)
y = torch.randint(0, 5533, (B, T), device=DEV)


def sync():
    torch.cuda.synchronize()


def t(fn, n=3):
    fn()
    sync()
    t0 = time.time()
    for _ in range(n):
        fn()
    sync()
    return (time.time() - t0) / n


def fwd():
    return m.forward_train(x)


with torch.no_grad():
    tf = t(fwd)
print("forward only (no_grad)  %.3fs" % tf)

logits, _ = m.forward_train(x)
ls = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(),
                                       y.reshape(-1), reduction="none")
loss = ls.mean()


def bwd():
    opt.zero_grad(set_to_none=True)
    logits, _ = m.forward_train(x)
    l2 = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(),
                                           y.reshape(-1), reduction="mean")
    l2.backward()


tb = t(bwd)
print("forward+backward (autocast off here) %.3fs" % tb)


def step():
    opt.zero_grad(set_to_none=True)
    logits, _ = m.forward_train(x)
    l2 = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(),
                                           y.reshape(-1), reduction="mean")
    l2.backward()
    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
    opt.step()


ts = t(step)
print("full step (fwd+bwd+clip+opt) %.3fs -> %.0f tok/s" % (ts, B * T / ts))

# breakdown: embedding, per-block, head
emb = m.emb(x)
temb = t(lambda: m.emb(x))
print("embed %.4fs" % temb)

# per-block timing with a quick manual loop (same shapes as forward_train)
h = emb
for i, blk in enumerate(m.blocks):
    t0 = time.time()
    with torch.no_grad():
        for _ in range(3):
            blk(h, 0, None)
    torch.cuda.synchronize()
    print("block %d (local=%s) %.3fs" % (i, i < m.n_local, (time.time() - t0) / 3))
print("n_local", m.n_local, "n_layers", m.n_layers, "d", m.d)
print("peak VRAM %.2f GiB" % (torch.cuda.max_memory_allocated() / 2**30))
