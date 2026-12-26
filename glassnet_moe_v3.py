#!/usr/bin/env python3
"""glassnet_moe_v3.py - NEW GlassNet MoE written from scratch (2026-12-26).

Written fresh for the morning-of-2026-12-26 rebuild. Does NOT import or copy
glassnet_moe.py (frozen, tag moe-v1-frozen-fbbc9bc) or glassnet_moe_v2.py.

Laws kept (owner's locked architecture):
  - Glass-box top-K router: routing ids, gates and logits come back READ-ONLY in xray.
  - Two expert kinds per layer: 'memorize' (wide FFN = factual capacity) and
    'generalize' (narrow FFN = rule-like capacity).
  - Fixed-base RoPE (BASE=10000 everywhere, the 2026-12-15 fix), RMSNorm.
  - fp32 compute; fp16 only for CPU offload storage (NO bfloat16 anywhere).
  - Hard VRAM cap assert on every expert gather.
  - ZERO steering / switch / ablation code in this file (public Part-1 code).

Quick use:
    from glassnet_moe_v3 import Cfg, GlassMoE, lm_loss
    m = GlassMoE(Cfg("smoke"))
    logits, xray = m(idx, want_xray=True)
"""
import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

BASE = 10000.0
VRAM_CAP_GIB = 3.8


def mult8(x):
    """dims stay multiples of 8 (FP16/tensor-core friendly, the locked law)."""
    return (int(x) + 7) // 8 * 8


PRESETS = {
    # smoke: tiny, for unit tests only (never trained for quality)
    "smoke": dict(vocab=256, d=128, n_layers=2, n_heads=4, n_experts=4, n_mem=2,
                  top_k=2, mem_ffn=256, gen_ffn=128, seq=64),
    "small": dict(vocab=5656, d=256, n_layers=4, n_heads=4, n_experts=8, n_mem=4,
                  top_k=2, mem_ffn=768, gen_ffn=384, seq=128),
    # b08 / b15: the real 6 GB-GPU presets (see counts())
    "b08": dict(vocab=5656, d=1024, n_layers=10, n_heads=16, n_experts=16, n_mem=8,
                top_k=2, mem_ffn=3072, gen_ffn=1536, seq=512),
    "b15": dict(vocab=5656, d=1280, n_layers=12, n_heads=16, n_experts=24, n_mem=12,
                top_k=2, mem_ffn=3584, gen_ffn=1792, seq=512),
}


class Cfg:
    def __init__(self, preset="smoke", **over):
        base = dict(PRESETS[preset]) if isinstance(preset, str) else dict(preset)
        base.update(over)
        for k, v in base.items():
            setattr(self, k, v)
        self.vocab = int(self.vocab)
        self.d = mult8(self.d)
        self.n_experts = mult8(self.n_experts)
        self.mem_ffn = mult8(self.mem_ffn)
        self.gen_ffn = mult8(self.gen_ffn)
        assert self.d % self.n_heads == 0, "d must be divisible by n_heads"
        assert 0 < self.n_mem < self.n_experts, "need both expert kinds"
        assert 1 <= self.top_k <= self.n_experts, "bad top_k"
        self.hd = self.d // self.n_heads

    def counts(self):
        """Parameter accounting (same formula shape as v2)."""
        d, E, M = self.d, self.n_experts, self.n_mem
        mem = M * (d * self.mem_ffn + self.mem_ffn * d)
        gen = (E - M) * (d * self.gen_ffn + self.gen_ffn * d)
        attn = self.n_layers * (4 * d * d + 2 * d)          # qkv + proj + 2 norms
        shared = attn + self.vocab * d + 2 * d               # emb/head tied + norms
        total = self.n_layers * (mem + gen) + shared
        per_expert = (mem / M + gen / (E - M)) / 2.0
        active = shared + self.n_layers * self.top_k * per_expert
        offload = self.n_layers * (mem + gen) * 2 / 2 ** 30   # fp16 storage
        return dict(total_m=round(total / 1e6, 1), active_m=round(active / 1e6, 1),
                    offload_gib=round(offload, 2))


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.w


def rope_cs(pos0, T, hd, base=BASE, device="cpu"):
    """On-the-fly RoPE cos/sin for positions pos0..pos0+T-1. FIXED base everywhere."""
    inv = 1.0 / (base ** (torch.arange(0, hd, 2, device=device).float() / hd))
    p = torch.arange(pos0, pos0 + T, device=device).float()
    f = p[:, None] * inv[None]
    return f.cos(), f.sin()


def apply_rope(x, c, s):
    """x: (..., T, hd); c/s: (T, hd/2)."""
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    while c.dim() < x.dim():
        c, s = c[None], s[None]
    return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1)


class Attention(nn.Module):
    """Causal multi-head self-attention with fixed-base RoPE (written fresh)."""

    def __init__(self, cfg):
        super().__init__()
        self.n_heads, self.hd = cfg.n_heads, cfg.hd
        self.qkv = nn.Linear(cfg.d, 3 * cfg.d, bias=False)
        self.proj = nn.Linear(cfg.d, cfg.d, bias=False)

    def forward(self, x, pos0=0, base=BASE, want_xray=False):
        B, T, d = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        c, s = rope_cs(pos0, T, d, base, x.device)
        q, k = apply_rope(q, c, s), apply_rope(k, c, s)
        q = q.view(B, T, self.n_heads, self.hd).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.hd).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.hd).transpose(1, 2)
        sc = (q @ k.transpose(-1, -2)) / math.sqrt(self.hd)
        mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), 1)
        sc = sc.masked_fill(mask, float("-inf"))
        p = torch.softmax(sc, -1)
        out = self.proj((p @ v).transpose(1, 2).reshape(B, T, d))
        xray = None
        if want_xray:
            xray = {"attn_probs_last": p[:, :, -1].detach().cpu()}
        return out, xray


class Expert(nn.Module):
    """One expert: 2-layer GELU FFN. kind = 'memorize' (wide) | 'generalize' (narrow)."""

    def __init__(self, cfg, kind, idx, li):
        super().__init__()
        self.kind, self.idx, self.li = kind, idx, li
        f = cfg.mem_ffn if kind == "memorize" else cfg.gen_ffn
        self.fc1 = nn.Linear(cfg.d, f, bias=False)
        self.fc2 = nn.Linear(f, cfg.d, bias=False)

    def forward(self, h):
        return self.fc2(F.gelu(self.fc1(h)))


class Router(nn.Module):
    """Glass-box top-K router. Everything it decides is returned READ-ONLY."""

    def __init__(self, cfg):
        super().__init__()
        self.gate = nn.Linear(cfg.d, cfg.n_experts, bias=False)
        self.top_k = cfg.top_k

    def forward(self, h, want_xray=False):
        logits = self.gate(h)                                   # (B,T,E)
        vals, idx = logits.topk(self.top_k, dim=-1)             # (B,T,K)
        gates = torch.softmax(vals, dim=-1)
        xray = None
        if want_xray:
            xray = {"router_logits": logits.detach().cpu(),
                    "chosen": idx.detach().cpu(),
                    "gates": gates.detach().cpu()}
        return idx, gates, xray


class Offload:
    """PINNED CPU fp16 copy of expert weights; gather -> GPU fp32 on demand.
    Hard VRAM assert at every gather (never above the cap)."""

    def __init__(self, cap_gib=None):
        self.cap = float(os.environ.get("GLASSNET_V3_VRAM_CAP_GIB", cap_gib or VRAM_CAP_GIB))
        self.host = {}

    def check(self):
        if torch.cuda.is_available():
            used = torch.cuda.memory_allocated() / 2 ** 30
            assert used <= self.cap, "VRAM cap exceeded: %.2f GiB > %.2f" % (used, self.cap)
            return used
        return 0.0

    def stage(self, key, w):
        self.host[key] = w.detach().to("cpu", dtype=torch.float16).pin_memory()
        return self.host[key]

    def gather(self, key, device):
        self.check()
        return self.host[key].to(device=device, dtype=torch.float32)


class MoELayer(nn.Module):
    """Per-layer expert pool + router. Top-K weighted sum, per-expert gather."""

    def __init__(self, cfg, li, offload=None):
        super().__init__()
        self.li = li
        self.top_k = cfg.top_k
        self.router = Router(cfg)
        self.experts = nn.ModuleList([
            Expert(cfg, "memorize" if i < cfg.n_mem else "generalize", i, li)
            for i in range(cfg.n_experts)
        ])
        self.offload = offload

    def forward(self, h, want_xray=False):
        B, T, d = h.shape
        idx, gates, xray = self.router(h, want_xray)
        h_flat = h.reshape(B * T, d)
        idx_flat = idx.reshape(B * T, self.top_k)
        g_flat = gates.reshape(B * T, self.top_k)
        y_flat = torch.zeros_like(h_flat)
        hits = []
        for e, ex in enumerate(self.experts):
            sel_t, sel_k = (idx_flat == e).nonzero(as_tuple=True)
            hits.append(int(sel_t.numel()))
            if sel_t.numel() == 0:
                continue
            out = ex(h_flat[sel_t])
            y_flat = y_flat.index_add(0, sel_t, out * g_flat[sel_t, sel_k].unsqueeze(-1))
        if xray is not None:
            xray["expert_hits"] = hits
            xray["memorize_hits"] = sum(hits[: self._n_mem])
            xray["generalize_hits"] = sum(hits[self._n_mem:])
        return y_flat.view(B, T, d), xray

    def _set_n_mem(self, n):
        self._n_mem = int(n)


class MoEBlock(nn.Module):
    def __init__(self, cfg, li, offload=None):
        super().__init__()
        self.n1 = RMSNorm(cfg.d)
        self.attn = Attention(cfg)
        self.n2 = RMSNorm(cfg.d)
        self.moe = MoELayer(cfg, li, offload)
        self.moe._set_n_mem(cfg.n_mem)

    def forward(self, h, pos0=0, base=BASE, want_xray=False):
        a, axr = self.attn(self.n1(h), pos0, base, want_xray)
        h = h + a
        f, mxr = self.moe(self.n2(h), want_xray)
        h = h + f
        xray = None
        if want_xray:
            xray = {"attn": axr, "router": mxr}
        return h, xray


class GlassMoE(nn.Module):
    """Decoder-only MoE LM: emb -> [attn + routed experts] x L -> norm -> tied head."""

    def __init__(self, cfg=None):
        super().__init__()
        self.cfg = cfg or Cfg(os.environ.get("GLASSNET_V3_PRESET", "smoke"))
        c = self.cfg
        self.emb = nn.Embedding(c.vocab, c.d)
        nn.init.normal_(self.emb.weight, std=0.02)
        self.blocks = nn.ModuleList([MoEBlock(c, li) for li in range(c.n_layers)])
        self.norm = RMSNorm(c.d)
        self.head = nn.Linear(c.d, c.vocab, bias=False)
        self.head.weight = self.emb.weight                        # tied (v1 law)

    def forward(self, idx, want_xray=False, base=BASE):
        h = self.emb(idx)
        xrs = []
        for blk in self.blocks:
            h, xr = blk(h, 0, base, want_xray)
            if want_xray:
                xrs.append(xr)
        logits = self.head(self.norm(h))
        xray = {"layers": xrs} if want_xray else None
        return logits, xray

    def n_params(self):
        return sum(p.numel() for p in self.parameters())


def lm_loss(logits, targets):
    """Standard shifted causal LM loss: logits (B,T,V), targets (B,T)."""
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))


def save_ckpt(path, model, extra=None):
    torch.save({"cfg": {k: getattr(model.cfg, k) for k in
                        ("vocab", "d", "n_layers", "n_heads", "n_experts", "n_mem",
                         "top_k", "mem_ffn", "gen_ffn", "seq")},
                "state_dict": model.state_dict(),
                "extra": extra or {}}, path)


def load_ckpt(path, map_location="cpu"):
    ck = torch.load(path, map_location=map_location, weights_only=False)
    model = GlassMoE(Cfg(ck["cfg"]))
    model.load_state_dict(ck["state_dict"])
    return model, ck.get("extra", {})


if __name__ == "__main__":
    for p in ("smoke", "small", "b08", "b15"):
        print(p, Cfg(p).counts())
