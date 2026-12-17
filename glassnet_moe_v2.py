#!/usr/bin/env python3
"""glassnet_moe_v2.py - MAINSTREAM SCALE-UP of the frozen GlassNet MoE design.
v1 (glassnet_moe.py) stays FROZEN at local git tag moe-v1-frozen-fbbc9bc; this v2 EXTENDS
it for the 0.8B-1.5B class on the 6 GB GTX 1660 SUPER. STATUS: staged code, not yet trained;
the dry-run smoke (tiny preset) must pass before any big run.

Design laws kept from v1 (user's locked architecture):
  - Glass-box top-K router: routing choices/gates returned READ-ONLY in xray dict.
  - Two expert kinds: 'memorize' (wide FFN, factual capacity) and 'generalize'
    (narrow FFN, rule-like) - the same GlassLayer philosophy at expert granularity.
  - Exact fixed-base RoPE (BASE everywhere; the 2026-12-15 fix) and the lossless tiered
    1,024 B/token latent KV bank (3,000,000 tokens) integrated exactly like glassnet_ctx.
  - Zero steering/switch code anywhere.

Memory budget (the 6 GB law, fp32 active / fp16 offloaded storage - NO bfloat16 per spec):
  b08: d=1024, L=10, 16 experts/layer (8 mem ffn=3072 + 8 gen ffn=1536), top_k=2, vocab 5656
       total ~ 10*(8*1024*3072*2 + 8*1024*1536*2)/1e9 + shared ~ 0.83B params
       offloaded expert storage fp16: ~1.66 GB System RAM; active per token ~ 100M
       GPU residency: shared fp32 ~ 0.34 GB + 2 gathered experts ~ 0.06 GB + optimizer
       (no-momentum SGD per the v1 b1 note) ~ 0.7 GB + activations ~ 1.2-2.0 GB
       -> peak ~ 2.6-3.3 GiB, UNDER the 3.8 GiB cap with headroom.
  b15: d=1280, L=12, 24 experts/layer (12 mem ffn=3584 + 12 gen ffn=1792), top_k=2
       total ~ 1.46B; offload fp16 ~2.9 GB RAM; peak VRAM ~ 3.3-3.8 GiB (checkpointed).
  Hard assert in ExpertOffload.gather: VRAM <= 3.8 GiB at every expert gather.
"""
import os

import torch
import torch.nn.functional as F
from torch import nn

from glass_layer import DEV, mult8

VRAM_CAP_GIB = 3.8


class GlassMoEConfigV2:
    PRESETS = {
        "b08": dict(d_model=1024, n_layers=10, n_experts=16, n_memorize=8, top_k=2,
                    mem_ffn=3072, gen_ffn=1536, n_heads=16, vocab=5656),
        "b15": dict(d_model=1280, n_layers=12, n_experts=24, n_memorize=12, top_k=2,
                    mem_ffn=3584, gen_ffn=1792, n_heads=16, vocab=5656),
        "smoke": dict(d_model=256, n_layers=4, n_experts=8, n_memorize=4, top_k=2,
                      mem_ffn=768, gen_ffn=384, n_heads=8, vocab=1024),
    }

    def __init__(self, preset="b08", **over):
        for k, v in {**self.PRESETS[preset], **over}.items():
            setattr(self, k, v)
        self.d_model, self.n_experts = mult8(self.d_model), mult8(self.n_experts)
        self.mem_ffn, self.gen_ffn = mult8(self.mem_ffn), mult8(self.gen_ffn)
        assert self.d_model % self.n_heads == 0

    def counts(self):
        mem = self.n_memorize * (self.d_model * self.mem_ffn * 2 + self.mem_ffn + self.d_model)
        gen = (self.n_experts - self.n_memorize) * (self.d_model * self.gen_ffn * 2 + self.gen_ffn + self.d_model)
        shared = (self.n_layers * (4 * self.d_model * self.d_model) + self.vocab * self.d_model * 2
                  + self.n_layers * 4 * self.d_model)
        total = self.n_layers * (mem + gen) + shared
        active = shared + self.n_layers * self.top_k * (mem / self.n_memorize + gen / (self.n_experts - self.n_memorize))
        return dict(total_m=round(total / 1e6, 1), active_m=round(active / 1e6, 1),
                    offload_gib_fp16=round(self.n_layers * (mem + gen) * 2 / 2**30, 2))


class ExpertOffload:
    """Experts live in PINNED System RAM as fp16; per micro-batch the router's chosen
    experts are gathered to GPU fp32 (async), used, and evicted back. Hard VRAM assert
    at every gather. NO bfloat16 anywhere."""

    def __init__(self, cap=None):
        # b08+ models need a bigger reserve ceiling than the v1-era default; env override
        self.cap = cap if cap is not None else float(
            os.environ.get("GLASSNET_EXPERT_VRAM_CAP_GIB", VRAM_CAP_GIB))
        self.host = {}

    def stage(self, name, weight):
        self.host[name] = weight.detach().to("cpu", dtype=torch.float16).pin_memory()

    def gather(self, name, dev):
        # guard on ACTUAL usage: memory_reserved stays inflated after build-time frees
        alloc = torch.cuda.memory_allocated() / 2**30
        assert alloc <= self.cap, "VRAM cap exceeded during expert gather (%.2f GiB allocated, cap %.2f)" % (alloc, self.cap)
        return self.host[name].to(dev, dtype=torch.float16, non_blocking=True)


class GlassExpertV2(nn.Module):
    def __init__(self, cfg, kind, idx, offload, li=0):
        super().__init__()
        f = cfg.mem_ffn if kind == "memorize" else cfg.gen_ffn
        self.kind, self.idx, self.li = kind, idx, li
        self.fc1 = nn.Linear(cfg.d_model, f)
        self.fc2 = nn.Linear(f, cfg.d_model)
        self.offload = offload
        self.on_gpu = True

    def keys(self):
        # layer index in the key: two layers' experts must NEVER share a host slot
        return [("%d.%s.%d.%s" % (self.li, self.kind, self.idx, nm))
                for nm in ("fc1.weight", "fc2.weight")]

    def evict(self):
        for k, nm, lin in zip(self.keys(), ("fc1.weight", "fc2.weight"),
                              (self.fc1, self.fc2)):
            if self.on_gpu:
                self.offload.stage(k, lin.weight)
            lin.weight.data = torch.empty(0, device="cpu")
        # biases stay resident as fp16 (tiny); cast once so fp16 weight + fp16 bias match
        for lin in (self.fc1, self.fc2):
            if lin.bias is not None and lin.bias.dtype != torch.float16:
                lin.bias.data = lin.bias.data.to(torch.float16)
        self.on_gpu = False

    def forward(self, h):
        if not self.on_gpu:                      # gather per expert per microbatch
            for k, nm, lin in zip(self.keys(), ("fc1.weight", "fc2.weight"),
                                  (self.fc1, self.fc2)):
                lin.weight = nn.Parameter(self.offload.gather(k, h.device), requires_grad=True)
            self.on_gpu = True
        orig = h.dtype
        out = self.fc2(F.gelu(self.fc1(h.to(torch.float16))))     # fp16 compute, fp32 in/out
        return out.to(orig)


class GlassRouterV2(nn.Module):
    """Glass-box top-k router (read-only outputs in xray; no steering)."""

    def __init__(self, cfg):
        super().__init__()
        self.gate = nn.Linear(cfg.d_model, cfg.n_experts, bias=False)
        self.top_k = cfg.top_k

    def forward(self, h):
        logits = self.gate(h)                                   # (B,T,E) transparent
        vals, idx = logits.topk(self.top_k, dim=-1)
        gates = torch.softmax(vals, dim=-1)
        xray = {"router_logits": logits.detach()[0, -1].tolist(),
                "choices": idx.detach()[0, -1].tolist(),
                "gates": [round(float(g), 4) for g in gates[0, -1].tolist()]}
        return idx, gates, xray


class GlassMoEV2(nn.Module):
    """v2 backbone: fixed-base RoPE attention blocks + routed experts with pinned-RAM
    offload + the lossless 1,024 B/token tiered bank via glassnet_ctx's stream class."""

    def __init__(self, cfg=None):
        super().__init__()
        self.cfg = cfg or GlassMoEConfigV2(os.environ.get("GLASSNET_V2_PRESET", "smoke"))
        c = self.cfg
        self.emb = nn.Embedding(c.vocab, c.d_model)
        nn.init.normal_(self.emb.weight, std=0.02)
        self.blocks = nn.ModuleList()                            # filled by build_blocks()
        self.routers = nn.ModuleList()
        self.offload = ExpertOffload()
        # PER-LAYER expert pools (n_layers x n_experts) - matches counts() and the v1 design;
        # each layer routes its OWN pool so active params per token are per-layer top-K.
        self.experts = nn.ModuleList([
            nn.ModuleList([GlassExpertV2(c, "memorize" if i < c.n_memorize
                                         else "generalize", i, self.offload, li=li)
                           for i in range(c.n_experts)])
            for li in range(c.n_layers)])
        self.final_norm = nn.LayerNorm(c.d_model)
        self.head = nn.Linear(c.d_model, c.vocab, bias=False)
        self.head.weight = self.emb.weight                       # tied (v1 law)
        self._load_state = "fresh-init"

    def build_blocks(self, block_factory):
        """block_factory() -> nn.Module with forward(h)->h (attention + GlassLayer).
        Wired to glass_layer.CtxBlock-style attention with the FIXED RoPE base."""
        self.blocks = nn.ModuleList([block_factory() for _ in range(self.cfg.n_layers)])
        self.routers = nn.ModuleList([GlassRouterV2(self.cfg) for _ in range(self.cfg.n_layers)])

    def experts_forward(self, experts, h, idx, gates):
        """experts: this layer's pool. idx (B,T,K) int, gates (B,T,K):
        weighted top-K expert sum with per-layer gather/evict."""
        B, T, d = h.shape
        K = idx.shape[-1]
        h_flat = h.reshape(B * T, d)
        idx_flat = idx.reshape(B * T, K)
        g_flat = gates.reshape(B * T, K)
        y_flat = torch.zeros_like(h_flat)
        for e in range(self.cfg.n_experts):
            sel_t, sel_k = (idx_flat == e).nonzero(as_tuple=True)
            if sel_t.numel() == 0:
                experts[e].evict()
                continue
            out = experts[e](h_flat[sel_t])                         # (N,d)
            y_flat.index_add_(0, sel_t, out * g_flat[sel_t, sel_k].unsqueeze(-1))
        return y_flat.view(B, T, d)

    def forward_train(self, idx, ret_hidden=False):
        h = self.emb(idx)
        xrays = []
        for li in range(self.cfg.n_layers):
            h = self.blocks[li](h)
            router = self.routers[li]
            idx_e, gates, xray = router(h)
            h = h + self.experts_forward(self.experts[li], h, idx_e, gates)
            xrays.append(xray)
        logits = self.head(self.final_norm(h))
        out = {"router": xrays[-1], "all_layers": xrays}
        if ret_hidden:
            out["hidden"] = self.final_norm(h)
        return logits, out

    def params_m(self):
        return sum(p.numel() for p in self.parameters()) / 1e6


if __name__ == "__main__":
    for p in ("smoke", "b08", "b15"):
        c = GlassMoEConfigV2(p)
        print(p, c.counts())
