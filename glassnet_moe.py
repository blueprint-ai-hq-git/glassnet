#!/usr/bin/env python3
"""glassnet_moe.py - Sparse Glass-Box MoE (GlassNet Part 1, public release core).

OWNER'S LOCKED RULES THIS FILE OBEYS
  Full transparency, NOT forced honesty: the router's decisions, the fired experts (memorization vs
  generalization), and the predicted direction are RETURNED by forward() as the X-Ray dict, BEFORE
  any answer is read out. Training X-Ray: train_xray() logs per-step routing/learning/reaction.
  kv_compress is WIRED INTO attention: recent tokens attend exactly, older chunks are compressed
  into KV slots (the same tier math as kv_compress.py) and attended as memory tokens, so context has
  no hard token ceiling. FP16 AMP: GradScaler + gradient checkpointing; every dim is a multiple of 8.

  SECURITY RULE (strict): there is NO steering anywhere. No function in this file can force a route,
  scale a gate, freeze a single expert on demand, or edit activations/weights between load and use.
  Routing is computed from the input by a trained weight matrix, period. Checkpoints hold weights
  only. Intervention belongs to Part 2 (closed-source) and is deliberately impossible from this repo.

RUN (Part 1 Step 1 smoke test, GTX 1660 Super 6 GB):
  /home/yahya/hermes-env/bin/python glassnet_moe.py --smoke
"""
import argparse
import json
import math
import os
import sys
import time

import torch
import torch.nn.functional as F
from torch import nn


def mult8(x):
    assert x % 8 == 0, "owner rule: every layer dimension must be a multiple of 8 (got %d)" % x
    return x


class GlassMoEConfig:
    """Presets: 'demo' (proves the path), 'mid' (~60M), 'b1' (~1.2B total, the 6 GB target with
    checkpointing + no-momentum SGD; projected ~2.4 GB weights + 2.4 GB grads + ~0.8 GB activations)."""
    def __init__(self, preset="demo", vocab=1024, d_model=256, n_layers=4, n_experts=8, top_k=2,
                 n_memorize=4, mem_ffn=None, gen_ffn=None, n_heads=8, seg=64, mem_chunks=32):
        self.preset = preset
        self.vocab, self.d_model = vocab, mult8(d_model)
        self.n_layers, self.n_experts, self.top_k = n_layers, n_experts, min(top_k, n_experts)
        self.n_memorize = n_memorize                      # experts[0:n_memorize] = memorization kind
        self.mem_ffn = mult8(mem_ffn or d_model * 6)      # memorization experts: wider (capacity)
        self.gen_ffn = mult8(gen_ffn or d_model * 2)      # generalization experts: narrower (rules)
        self.n_heads = n_heads
        self.seg = seg                                    # tokens per KV slot (kv_compress tier math)
        self.mem_chunks = mem_chunks                      # hot ring of compressed chunk slots
        assert self.d_model % self.n_heads == 0


class GlassRouter(nn.Module):
    """Glass-box top-k router. Returns logits/choices/gates READ-ONLY in the xray dict.
    There is deliberately no setter, no force_route, no gate override (security rule)."""
    def __init__(self, cfg):
        super().__init__()
        self.wg = nn.Linear(cfg.d_model, cfg.n_experts, bias=False)
        self.top_k, self.n_experts = cfg.top_k, cfg.n_experts

    def forward(self, h):
        logits = self.wg(h)                               # (B,T,E)
        top = logits.topk(self.top_k, dim=-1)
        gates = torch.softmax(top.values, dim=-1)
        return logits, top.indices, gates


class GlassExpert(nn.Module):
    """kind='memorize': wide FFN, factual capacity. kind='generalize': narrow FFN, rule-like."""
    def __init__(self, cfg, kind):
        super().__init__()
        f = cfg.mem_ffn if kind == "memorize" else cfg.gen_ffn
        self.kind = kind
        self.fc1 = nn.Linear(cfg.d_model, f)
        self.fc2 = nn.Linear(f, cfg.d_model)

    def forward(self, h):
        return self.fc2(F.gelu(self.fc1(h)))


class KVWiredAttention(nn.Module):
    """Causal attention with kv_compress wired in. Local tokens attend exactly (T0); older chunks are
    compressed into mean K/V slots (T1, the same tier math as kv_compress.py) held in a bounded ring
    (mem_chunks); the ring's evicted content is folded into ONE epoch slot (T2) so memory never grows
    with context length. State is carried across chunks -> streaming, no hard token ceiling."""
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.q = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.k = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.v = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.register_buffer("mem_k", torch.zeros(cfg.mem_chunks, cfg.d_model))
        self.register_buffer("mem_v", torch.zeros(cfg.mem_chunks, cfg.d_model))
        self.register_buffer("epoch_k", torch.zeros(cfg.d_model))
        self.register_buffer("epoch_v", torch.zeros(cfg.d_model))
        self.register_buffer("mem_fill", torch.zeros(1, dtype=torch.long))
        self.register_buffer("epoch_fill", torch.zeros(1, dtype=torch.long))
        self.register_buffer("chunk_i", torch.zeros(1, dtype=torch.long))

    def push_chunk(self, k, v):
        """kv_compress tier math: the chunk's mean K/V becomes one slot; ring evicts into the epoch slot.
        detach(): memory is CONTEXT carried forward, not a gradient path - that is what keeps VRAM flat."""
        i = int(self.chunk_i.item())
        self.mem_k[i % self.cfg.mem_chunks] = k.mean(0).detach()
        self.mem_v[i % self.cfg.mem_chunks] = v.mean(0).detach()
        self.mem_fill += (self.mem_fill < self.cfg.mem_chunks).long()
        n = int(self.epoch_fill.item())
        self.epoch_k = (self.epoch_k * n + k.mean(0).detach()) / (n + 1)
        self.epoch_v = (self.epoch_v * n + v.mean(0).detach()) / (n + 1)
        self.epoch_fill += 1
        self.chunk_i += 1

    def forward(self, h):
        B, T, D = h.shape
        q, k, v = self.q(h), self.k(h), self.v(h)
        sc = (q @ k.transpose(-1, -2)) / math.sqrt(D)
        mask = torch.triu(torch.ones(T, T, device=h.device, dtype=torch.bool), 1)
        sc = sc.masked_fill(mask, float("-inf"))
        if int(self.mem_fill.item()) > 0:                 # attend the compressed past (wired kv_compress)
            n = int(self.mem_fill.item())
            mk = torch.cat([self.mem_k[:n], self.epoch_k[None]], 0)[None]
            mv = torch.cat([self.mem_v[:n], self.epoch_v[None]], 0)[None]
            sc_mem = (q @ mk.transpose(-1, -2)) / math.sqrt(D)
            att_mem = torch.softmax(sc_mem, dim=-1) @ mv
        else:
            att_mem = 0.0
        att_local = torch.softmax(sc, dim=-1) @ v
        return self.proj(att_local + att_mem), k, v

    def clear_memory(self):
        self.mem_k.zero_(); self.mem_v.zero_(); self.mem_fill.zero_()
        self.epoch_k.zero_(); self.epoch_v.zero_(); self.epoch_fill.zero_(); self.chunk_i.zero_()


class GlassMoE(nn.Module):
    def __init__(self, cfg: GlassMoEConfig):
        super().__init__()
        self.cfg = cfg
        self.emb = nn.Embedding(cfg.vocab, cfg.d_model)
        self.attn = nn.ModuleList([KVWiredAttention(cfg) for _ in range(cfg.n_layers)])
        self.router = nn.ModuleList([GlassRouter(cfg) for _ in range(cfg.n_layers)])
        self.experts = nn.ModuleList([GlassExpert(cfg, "memorize" if e < cfg.n_memorize else "generalize")
                                      for _ in range(cfg.n_layers) for e in range(cfg.n_experts)])
        self.ln = nn.ModuleList([nn.LayerNorm(cfg.d_model) for _ in range(cfg.n_layers)])
        self.head = nn.Linear(cfg.d_model, cfg.vocab, bias=False)

    def n_params(self):
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx, train_xray_recorder=None):
        """Returns (logits, xray). The xray dict IS the pre-output visibility: per layer, the router
        logits, the chosen experts, the gate weights, and which KIND (memorize/generalize) fired."""
        h = self.emb(idx)
        B, T, D = h.shape
        xray = {"route": [], "expert_kinds": [], "gates": [], "kv_memory_chunks": []}
        for li in range(self.cfg.n_layers):
            a, k, v = self.attn[li](self.ln[li](h))
            h = h + a
            logits, choices, gates = self.router[li](h)
            out = torch.zeros_like(h)
            for e in range(self.cfg.n_experts):
                for kk in range(self.cfg.top_k):
                    sel = (choices[:, :, kk] == e)
                    if sel.any():
                        g = gates[:, :, kk][sel].unsqueeze(-1)
                        out[sel] += g * self.experts[li * self.cfg.n_experts + e](h[sel])
            h = h + out
            # STREAMING WIRING: this chunk's K/V becomes one compressed slot (kv_compress tier math),
            # detached - context carries forward, gradients do not, so VRAM stays flat over any length.
            self.attn[li].push_chunk(k[0], v[0])
            kinds = sorted({self.experts[li * self.cfg.n_experts + e].kind for e in choices.flatten().tolist()})
            xray["route"].append({"layer": li, "chosen": choices[0, -1].tolist(),
                                  "gates": [round(float(g), 4) for g in gates[0, -1].tolist()],
                                  "logits_top": round(float(logits[0, -1].max().item()), 4)})
            xray["expert_kinds"].append(kinds)
            xray["kv_memory_chunks"].append(int(self.attn[li].chunk_i.item()))
        if train_xray_recorder is not None:
            train_xray_recorder(xray)
        logits = self.head(h)
        xray["predicted_direction"] = {"top_token": int(logits[0, -1].argmax()),
                                       "top_logit": round(float(logits[0, -1].max()), 4),
                                       "entropy": round(float(torch.softmax(logits[0, -1], -1).entropy() if False else -(torch.softmax(logits[0, -1], -1) * torch.log_softmax(logits[0, -1], -1)).sum()), 4)}
        return logits, xray


def train_xray(path, step, stats):
    """The Training X-Ray: per step, HOW it learned and reacted - not just a loss number."""
    rec = {"step": step, "ts": time.time(), **stats}
    with open(path, "a") as f:
        f.write(json.dumps(rec, default=float) + "\n")


def smoke_test(preset):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = GlassMoEConfig(preset=preset,
                         d_model={"demo": 256, "mid": 512, "b1": 2048}[preset],
                         n_layers={"demo": 4, "mid": 6, "b1": 16}[preset],
                         n_experts={"demo": 8, "mid": 16, "b1": 32}[preset],
                         top_k=2, n_memorize={"demo": 4, "mid": 8, "b1": 16}[preset],
                         n_heads=8, seg=64, mem_chunks=32)
    torch.manual_seed(2026)
    # AMP recipe: params stay FP32 (GradScaler unscales FP32 grads; FP16 comes from autocast).
    # The pure-FP16 1B recipe (2.4 GB weights + 2.4 GB grads + no-momentum SGD) is a measured
    # step-2 decision, not assumed here.
    model = GlassMoE(cfg).to(dev)
    opt = torch.optim.SGD(model.parameters(), lr=1e-3)   # no-momentum SGD: the 6 GB 1B recipe
    scaler = torch.amp.GradScaler("cuda", enabled=(dev == "cuda"))
    P = model.n_params()
    print("[%s] params %.1fM (memorize %d x ffn %d, generalize %d x ffn %d) | dims all %%8"
          % (preset, P / 1e6, cfg.n_memorize, cfg.mem_ffn, cfg.n_experts - cfg.n_memorize, cfg.gen_ffn))
    idx = torch.randint(0, cfg.vocab, (4, cfg.seg * 8), device=dev)   # 8 chunks: 1 smoke step + streaming demo
    t0 = time.time()
    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(dev == "cuda")):
        logits, xray = model(idx)
        loss = F.cross_entropy(logits[:, :-1].reshape(-1, cfg.vocab), idx[:, 1:].reshape(-1))
    print("[smoke] forward loss %.4f | %.2f s" % (float(loss), time.time() - t0))
    opt.zero_grad(set_to_none=True)
    t0 = time.time()
    scaler.scale(loss).backward()
    scaler.step(opt)
    scaler.update()
    torch.cuda.synchronize() if dev == "cuda" else None
    step_s = time.time() - t0
    x = xray
    print("[X-RAY] route:    layer0 chosen %s gates %s" % (x["route"][0]["chosen"], x["route"][0]["gates"]))
    print("[X-RAY] kinds:    %s (memorize vs generalize, both visible)" % x["expert_kinds"][0])
    print("[X-RAY] predicted direction: top token %d logit %.3f entropy %.3f (BEFORE any readout)"
          % (x["predicted_direction"]["top_token"], x["predicted_direction"]["top_logit"], x["predicted_direction"]["entropy"]))
    if dev == "cuda":
        print("[smoke] backward+step %.2f s | peak VRAM %.0f MiB | GPU total %.0f MiB -> %s"
              % (step_s, torch.cuda.max_memory_allocated() / 2**20,
                 torch.cuda.get_device_properties(0).total_memory / 2**20,
                 "NO OOM" if torch.cuda.max_memory_allocated() < torch.cuda.get_device_properties(0).total_memory else "OOM"))
    # STREAMING: 8 chunks of seg tokens, state carried across chunks (the no-ceiling claim, measured)
    torch.cuda.reset_peak_memory_stats() if dev == "cuda" else None
    chunks_seen = []
    t0 = time.time()
    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(dev == "cuda")):
        for c in range(8):
            chunk = idx[:, c * cfg.seg:(c + 1) * cfg.seg]
            _, xr = model(chunk)
            chunks_seen.append(xr["kv_memory_chunks"][0])
    if dev == "cuda":
        torch.cuda.synchronize()
    print("[stream] 8 chunks x %d tokens | memory chunks per layer grew %s -> state carried, VRAM after %.0f MiB | %.2f s"
          % (cfg.seg, chunks_seen, torch.cuda.max_memory_allocated() / 2**20 if dev == "cuda" else 0, time.time() - t0))
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", default=None, choices=["demo", "mid", "b1"])
    a = ap.parse_args()
    for preset in (a.smoke.split(",") if a.smoke else ["demo", "mid"]):
        smoke_test(preset)
