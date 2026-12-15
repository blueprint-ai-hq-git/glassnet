#!/usr/bin/env python3
"""offload_train.py - real machinery for the b08 offloaded MoE (smoke + distillation).
Design (fits 6 GB next to Sober's ~1.1 GiB, respects the fp32-default/no-bf16 law):
  - shared params (emb/attention/routers/head/final_norm): fp32 on GPU
  - experts: fp16 GPU copies for compute, fp32 MASTER weights in pinned System RAM
  - OffloadSGD: fp32 master -= lr * grad (no momentum, v1 b1 law); host fp16 cache
    refreshed after each update; per-layer gather/evict via ExpertOffload
  - worst-case all-resident experts fp16 = 1.41 GiB (b08) -> peak VRAM target <= 3.4 GiB
"""
import time

import torch
import torch.nn.functional as F

from glass_layer import DEV
from glassnet_moe_v2 import GlassMoEConfigV2, GlassMoEV2
from glassnet_ctx import BASE

VOCAB = 5656


def build_b08(vocab=VOCAB):
    """b08 model with REAL fixed-base RoPE attention blocks + per-layer routed experts."""
    c = GlassMoEConfigV2("b08", vocab=vocab)
    m = GlassMoEV2(c)

    def make_block():
        d, n_heads = c.d_model, c.n_heads
        hd = d // n_heads

        class Block(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.n1 = torch.nn.LayerNorm(d)
                self.qkv = torch.nn.Linear(d, 3 * d, bias=False)
                self.proj = torch.nn.Linear(d, d, bias=False)
                self.n2 = torch.nn.LayerNorm(d)
                self.g = torch.nn.Linear(d, d * 2, bias=False)
                self.hd = hd

            def forward(self, h):
                # long solo examples: gradient checkpointing (repo precedent: ckpt at long T)
                if self.training and h.shape[1] > 512:
                    from torch.utils.checkpoint import checkpoint as _ck
                    return _ck(self._fwd, h, use_reentrant=False)
                return self._fwd(h)

            def _fwd(self, h):
                B, T, _ = h.shape
                q, k, v = self.qkv(self.n1(h)).chunk(3, dim=-1)
                inv = 1.0 / (BASE ** (torch.arange(0, hd, 2, device=h.device).float() / hd))
                p = torch.arange(T, device=h.device).float()[:, None] * inv[None]
                c_, s_ = p.cos()[None, None], p.sin()[None, None]

                def rope(x):
                    x = x.view(B, T, n_heads, hd).transpose(1, 2)
                    x1, x2 = x[..., ::2], x[..., 1::2]
                    return torch.stack([x1 * c_ - x2 * s_, x1 * s_ + x2 * c_], dim=-1).flatten(-2)
                q, k = rope(q), rope(k)
                v = v.view(B, T, n_heads, hd).transpose(1, 2)
                sc = q @ k.transpose(-1, -2) / (hd ** 0.5)
                keep = torch.tril(torch.ones(T, T, device=h.device, dtype=torch.bool))
                att = torch.softmax(sc.masked_fill(~keep, float("-inf")), -1) @ v
                h = h + self.proj(att.transpose(1, 2).reshape(B, T, d))
                a, b = self.g(self.n2(h)).chunk(2, dim=-1)
                return h + a * torch.sigmoid(b) * b
        return Block()
    m.build_blocks(make_block)
    m = m.to(DEV)
    return m, c


def expert_param_iter(m):
    for li, pool in enumerate(m.experts):
        for ei, e in enumerate(pool):
            for mod in (e.fc1, e.fc2):
                yield (li, ei, mod.weight is e.fc1.weight and "w1" or "w2"), mod.weight
                if mod.bias is not None:
                    yield (li, ei, ("b1" if mod is e.fc1 else "b2")), mod.bias


def is_expert_param(m, p):
    return any(p is mod.weight or (mod.bias is not None and p is mod.bias)
               for pool in m.experts for e in pool for mod in (e.fc1, e.fc2))


class OffloadSGD:
    """fp32 masters in pinned RAM; fp16 GPU compute copies; no-momentum SGD."""

    def __init__(self, model, lr=1e-4):
        self.lr = lr
        self.model = model
        self.masters = {}     # (li, ei, tag) -> fp32 pinned CPU tensor
        for (li, ei, tag), p in expert_param_iter(model):
            self.masters[(li, ei, tag)] = p.detach().to("cpu", dtype=torch.float32).pin_memory()
        # evict AFTER masters are captured; host cache = master.half()
        self.evict_all()

    def _keys(self, li, ei):
        e = self.model.experts[li][ei]
        return dict(zip(("w1", "w2"), e.keys()))

    def refresh_host(self, li, ei, dev):
        e = self.model.experts[li][ei]
        keys = self._keys(li, ei)
        for tag in ("w1", "w2"):
            self.offload_host(keys[tag], self.masters[(li, ei, tag)], dev)

    def offload_host(self, key, master, dev):
        self.model.experts[int(key.split(".")[0])].offload if False else None
        exp = self._expert_by_key(key)
        exp.offload.host[key] = master.to(dev, dtype=torch.float16, non_blocking=True).to("cpu", dtype=torch.float16).pin_memory()

    def _expert_by_key(self, key):
        li, kind, ei = key.split(".")[:3]
        return self.model.experts[int(li)][int(ei)]

    def gather_layer(self, li, dev=DEV):
        for ei in range(self.model.cfg.n_experts):
            e = self.model.experts[li][ei]
            for k, nm, lin in zip(e.keys(), ("fc1.weight", "fc2.weight"), (e.fc1, e.fc2)):
                lin.weight = torch.nn.Parameter(e.offload.gather(k, dev), requires_grad=True)
            e.on_gpu = True

    def evict_layer(self, li):
        for ei in range(self.model.cfg.n_experts):
            self.model.experts[li][ei].evict()

    def evict_all(self):
        for li in range(self.model.cfg.n_layers):
            self.evict_layer(li)

    def step(self):
        for (li, ei, tag), master in self.masters.items():
            e = self.model.experts[li][ei]
            p = (e.fc1 if tag in ("w1", "b1") else e.fc2)
            g = p.weight.grad if tag in ("w1", "w2") else p.bias.grad
            if g is not None:
                master.add_(g.detach().float().cpu(), alpha=-self.lr)
                (p.weight if tag in ("w1", "w2") else p.bias).grad = None
        # refresh host caches to the updated masters
        for li in range(self.model.cfg.n_layers):
            for ei in range(self.model.cfg.n_experts):
                e = self.model.experts[li][ei]
                keys = self._keys(li, ei)
                for tag in ("w1", "w2"):
                    e.offload.host[keys[tag]] = self.masters[(li, ei, tag)].to(
                        torch.float16).pin_memory()


def smoke_b08(steps=10, T=512, lr=1e-4, vocab=VOCAB):
    torch.manual_seed(2026)
    m, c = build_b08(vocab=vocab)
    shared = [p for p in m.parameters() if not is_expert_param(m, p)]
    opt_shared = torch.optim.SGD(shared, lr=lr)
    off = OffloadSGD(m, lr=lr)
    print("b08 built: %.1fM params | counts %s" % (m.params_m(), c.counts()))
    x = torch.randint(0, vocab, (1, T), device=DEV)
    y = torch.randint(0, vocab, (1, T), device=DEV)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    for step in range(steps):
        for li in range(c.n_layers):
            off.gather_layer(li)
        logits, xray = m.forward_train(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), y.reshape(-1))
        opt_shared.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(shared, 1.0)
        opt_shared.step()
        off.step()
        off.evict_all()
        torch.cuda.empty_cache()
        peak = torch.cuda.max_memory_allocated() / 2**30
        print("step %d loss %.3f | peak VRAM %.2f GiB | %.1f s"
              % (step, float(loss), peak, time.time() - t0))
        assert peak <= 3.4, "SMOKE OVER CAP: %.2f GiB" % peak
    print("SMOKE VERDICT: PASS | final peak %.2f GiB | %.0f s total"
          % (torch.cuda.max_memory_allocated() / 2**30, time.time() - t0))
    del m, off
    torch.cuda.empty_cache()
    return True


if __name__ == "__main__":
    smoke_b08()
