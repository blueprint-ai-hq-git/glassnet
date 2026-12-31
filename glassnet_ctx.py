#!/usr/bin/env python3
"""glassnet_ctx.py - SIZE-INVARIANT CONTEXT for native GlassNet (owner spec 2026-12-13).

MEMORY LAW (asserted in code, hard requirement):
  Global KV = ONE shared 512-element FP16 latent per token = 512*2 = 1,024 bytes/token,
  IDENTICAL for 1M / 10M / 50M / 100M parameters (parameters scale ONLY in GlassLayer width /
  d_model / layer count - the KV budget is untouchable by size).
  Local layers = fixed 256-token sliding window, total local KV <= 2 MiB at every size.

Design:
  - First n_local layers: full softmax attention inside a 256-token sliding window (RoPE q/k
    on the fly, V untouched, per-head maps + head_out exposed).
  - ONE latent per token: lat_t = W_lat(RMS(h_t)) from the post-local stack - SHARED by every
    global layer (keys = latents rotated by RoPE per chunk; values = raw latents, V untouched).
  - Global attention = online-softmax CHUNKED over the latent bank (4,096 slots/chunk) - a
    2.9M-token history never materializes T x T on the 6 GB card.
  - RoPE cos/sin computed ON THE FLY per chunk (a 3M table would cost >1 GB); NTK-aware base
    scaling at inference (train short at base 10000, extend to 3M positions).
  - X-Ray + Causal Lie Detector: latent slot values readable; per-head maps over latents;
    ablations zero slots (necessity) or keep ONLY top slots (sufficiency).
    NO steering/switch code anywhere.
"""
import math
import os
import sys

import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from glass_layer import GlassLayer, DEV, RUNS  # noqa: E402
from glassnet_native import RMSNorm  # noqa: E402

WINDOW = 256
LATENT = 512
MAX_CTX = 3_000_000
HEADROOM = 100_000
LAT_BYTES_PER_TOKEN = LATENT * 2          # fp16 -> EXACTLY 1,024 bytes/token
N_HEADS = 4


class PlainFFN(nn.Module):
    """2026-12-28: matched BLACK-BOX control FFN for the chat line (the "plain twin").
    Same shapes as GlassLayer (d -> f -> d, same params), GELU + dense instead of hard top-k
    selection + gate, and no X-ray. Activated only by GLASSNET_PLAIN_FFN=1 so that every
    existing path stays exactly the GlassLayer path."""

    def __init__(self, d, n_feat, k):
        super().__init__()
        self.d, self.n_feat, self.k = d, n_feat, k
        self.W1 = nn.Linear(d, n_feat, bias=True)
        self.W2 = nn.Linear(n_feat, d, bias=True)

    def forward(self, x, ablate=None):
        return self.W2(F.gelu(self.W1(x))), None
BASE = 10000.0

CONFIGS = {
    "1M":   dict(d=128, n_layers=2, n_local=1, f=1024,  k=512),
    "10M":  dict(d=256, n_layers=4, n_local=1, f=4096,  k=1024),
    "50M":  dict(d=512, n_layers=6, n_local=2, f=7168,  k=1024),
    "100M": dict(d=768, n_layers=8, n_local=2, f=6144,  k=1024),
}


def cs(pos0, T, hd, base=BASE, device="cpu", pos=None):
    """On-the-fly RoPE cos/sin for positions pos0..pos0+T-1 (or an explicit pos tensor)."""
    inv = 1.0 / (base ** (torch.arange(0, hd, 2, device=device).float() / hd))
    p = pos if pos is not None else torch.arange(pos0, pos0 + T, device=device).float()
    f = p[:, None].float() * inv[None]
    return f.cos(), f.sin()


def _rope(x, c, s):
    """x: (..., T, hd); c/s: (T, hd/2) broadcast to x."""
    x1, x2 = x[..., :x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    while c.dim() < x.dim():
        c, s = c[None], s[None]
    return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1)


class CtxBlock(nn.Module):
    def __init__(self, d, f, k, local):
        super().__init__()
        self.local = local
        self.n1 = RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.hd_l = d // N_HEADS
        self.hd_g = LATENT // N_HEADS
        if local:
            self.proj = nn.Linear(d, d, bias=False)
        else:
            self.qk = nn.Linear(d, LATENT, bias=False)
            self.o = nn.Linear(LATENT, d, bias=False)
        self.n2 = RMSNorm(d)
        # 2026-12-28: GLASSNET_PLAIN_FFN=1 swaps in the matched black-box control (PlainFFN);
        # unset (default) is the GlassLayer path every existing checkpoint/trainer uses.
        self.ffn = (PlainFFN(d, f, k) if os.environ.get("GLASSNET_PLAIN_FFN") == "1"
                    else GlassLayer(d, f, k))

    def attention(self, h, pos0, latbank=None, base=BASE, want_xray=False,
                  ablate_heads=None, ablate_slots=None, bank_get=None):
        """Local: window attention within the chunk (training) - streaming uses Stream._run_local.
        Global: online-softmax chunked attention over the latent bank. pos0 = absolute start.
        bank_get(c0,c1): System-RAM tiered bank fetch (CPU -> GPU on demand); falls back to
        plain indexing of `latbank` when absent. NO T x T materialization either way."""
        B, T, d = h.shape
        if self.local:
            q, k, v = self.qkv(h).chunk(3, dim=-1)
            c, s = cs(pos0, T, d, base, h.device)          # rotate FULL vector, then split heads
            q = _rope(q, c, s)
            k = _rope(k, c, s)
            q = q.view(B, T, N_HEADS, self.hd_l).transpose(1, 2)
            k = k.view(B, T, N_HEADS, self.hd_l).transpose(1, 2)
            v = v.view(B, T, N_HEADS, self.hd_l).transpose(1, 2)
            # ---- TILED causal window attention: q-blocks of 512, keys [t0-W, t1) ----
            # (B,H,T,T) monolith is gone; peak = B*H*TILE*(TILE+W). Checkpointed per tile for T > 2048.
            TILE = 512
            outs, probs_last, head_last = [], None, None

            def _tile(qb, kb, vb, qpa, kpa):
                sc = qb @ kb.transpose(-1, -2) / math.sqrt(self.hd_l)
                sc = sc.masked_fill(kpa[None, None, None, :] > qpa[None, None, :, None], float("-inf"))
                pb = torch.softmax(sc, -1)
                return pb @ vb, pb

            for t0 in range(0, T, TILE):
                t1 = min(t0 + TILE, T)
                klo = max(0, pos0 + t0 - WINDOW) - pos0
                khi = t1
                qb, kb, vb = q[:, :, t0:t1], k[:, :, klo:khi], v[:, :, klo:khi]
                qpa = pos0 + torch.arange(t0, t1, device=h.device)
                kpa = pos0 + torch.arange(klo, khi, device=h.device)
                if T > 2048:                     # gradient checkpointing on long sequences
                    att_blk, pb = torch.utils.checkpoint.checkpoint(
                        _tile, qb, kb, vb, qpa, kpa, use_reentrant=False)
                else:
                    att_blk, pb = _tile(qb, kb, vb, qpa, kpa)
                outs.append(att_blk.transpose(1, 2).reshape(B, t1 - t0, d))
                if t1 == T:
                    probs_last = pb[:, :, -1].detach()
                    head_last = att_blk[0, :, -1].detach()
            att = torch.cat(outs, dim=1)          # (B,H,T,hd)
            out = self.proj(att)
            if want_xray:
                top = probs_last.argsort(-1, descending=True)[:, :3]
                return out, {"kind": "local", "attn_probs_last": probs_last,
                             "head_out": head_last, "top_tokens": top}
            return out, None
        # ---- global over the shared latent bank: online softmax in adaptive slot chunks ----
        # chunk shrinks for very long T so peak score memory stays bounded (no T x 4096 fp32 wall)
        q = self.qk(h).float()
        c, s = cs(pos0, T, LATENT, base, h.device)         # rotate FULL 512-dim q, then split
        q = _rope(q, c, s)
        q = q.view(B, T, N_HEADS, self.hd_g).transpose(1, 2)              # (B,H,T,128)
        n_seen = pos0 + T
        chunk = max(256, min(4096, int(2.5e6 // max(1, T))))               # ~(H*T*chunk) fp32 <= ~0.4 GiB
        if T > 8192:
            chunk = 256                                                    # extreme T: halve recompute peak
        m_run = torch.full((B, N_HEADS, T, 1), float("-inf"), device=h.device)
        l_run = torch.zeros(B, N_HEADS, T, 1, device=h.device)
        acc = torch.zeros(B, N_HEADS, T, self.hd_g, device=h.device)
        probs_last = None
        last_c0 = 0
        _fetch = bank_get if bank_get is not None else (
            (lambda a, b: latbank[:, a:b]) if (latbank is not None and latbank.dim() == 3)
            else (lambda a, b: latbank[a:b]))
        for c0 in range(0, n_seen, chunk):
            c1 = min(c0 + chunk, n_seen)
            lat = _fetch(c0, c1)
            qpos = pos0 + torch.arange(T, device=h.device)
            kpos_t = torch.arange(c0, c1, device=h.device)

            def _chunk_core(q_, lat_c, m_run, l_run, acc, kpos_t, c0=c0, c1=c1, ret_probs=False):
                lat_f = lat_c.float()
                kc, ks = cs(0, 0, LATENT, base, h.device, pos=torch.arange(c0, c1, device=h.device).float())
                keys = _rope(lat_f, kc, ks)                                   # K rotated, V raw
                if lat_f.dim() == 2:                                          # shared bank (classic)
                    # BUG 2026-12-26: was keys.view(1, N_HEADS, c1 - c0, hd) - that reshapes the
                    # (c, 512) bank token-major into a head-major view, SCRAMBLING tokens across
                    # heads (only token 0 right). forward_train(B=1) takes this branch (lat[0]),
                    # forward_train(B=2) and BatchCached/the generator take the per-row branch
                    # below, so every single-chunk (<~513-token) training row was trained on a
                    # different global attention than the one eval_speech.py generates with:
                    # logits differed by up to 13.28 (cos 0.61) on the same 7 tokens.
                    k = keys.view(1, c1 - c0, N_HEADS, self.hd_g).transpose(1, 2).expand(B, -1, -1, -1)
                    v = lat_f.view(1, c1 - c0, N_HEADS, self.hd_g).transpose(1, 2).expand(B, -1, -1, -1)
                else:                                                         # per-row bank (B,c,512)
                    k = keys.view(B, c1 - c0, N_HEADS, self.hd_g).transpose(1, 2)
                    v = lat_f.view(B, c1 - c0, N_HEADS, self.hd_g).transpose(1, 2)
                sc = q_ @ k.transpose(-1, -2) / math.sqrt(self.hd_g)
                sc = sc.masked_fill(kpos_t[None, None, None, :] > qpos[None, None, :, None], float("-inf"))
                if ablate_slots is not None:                                  # lie detector: hide slots
                    # ablate_slots are ABSOLUTE bank positions; translate to this chunk's local ids
                    for t_rel, slots in ablate_slots.items():
                        loc = [s0 - c0 for s0 in slots if c0 <= s0 < c1]
                        if loc:
                            sc[:, :, t_rel, torch.as_tensor(loc, device=h.device)] = float("-inf")
                # memory-lean online softmax: single-buffer nan_to_num path (~half the temporaries).
                # invalid rows (all -inf) produce -inf-(-inf)=NaN -> nan_to_num maps them to 0 exactly.
                m_new = torch.maximum(m_run, sc.max(-1, keepdim=True).values)
                p = torch.exp(sc - m_new).nan_to_num(0.0)
                factor = torch.exp(m_run - m_new).nan_to_num(0.0)             # both -inf -> factor 0
                l_new = l_run * factor + p.sum(-1, keepdim=True)
                acc_new = acc * factor + p @ v
                return (m_new, l_new, acc_new, (p / l_new) if ret_probs else None)

            if T > 2048 and torch.is_grad_enabled() and ablate_slots is None:
                # nested checkpoint: backward-recompute discards per-chunk temps (O(N^2) saved
                # activations at 19k tokens would not fit); eval/no_grad path runs directly.
                m_run, l_run, acc, _ = torch.utils.checkpoint.checkpoint(
                    _chunk_core, q, lat, m_run, l_run, acc, kpos_t, use_reentrant=False)
            else:
                want_probs = want_xray and c1 == n_seen
                m_run, l_run, acc, pnorm = _chunk_core(q, lat, m_run, l_run, acc, kpos_t,
                                                       ret_probs=want_probs)
                if pnorm is not None:
                    probs_last = pnorm.detach()
                if c1 == n_seen:
                    last_c0 = c0
        out = self.o((acc / l_run).transpose(1, 2).reshape(B, T, LATENT))
        if want_xray:
            return out, {"kind": "global", "attn_probs_last": probs_last,
                         "chunk_start": last_c0,
                         "latents": _fetch(0, n_seen).detach(),
                         "top_slots": probs_last[0].argsort(-1, descending=True)[:, :8].detach()}
        return out, None

    def forward(self, x, pos0, latbank=None, base=BASE, want_xray=False,
                ablate_heads=None, ablate_slots=None, bank_get=None, ablate_feats=None):
        # ablate_feats (2026-12-28): {t: feature ids} passed straight to the GlassLayer so the
        # X-ray's own "because of feature #id" claim can be tested by switching those features
        # OFF and watching the answer logit move (the causal lie detector for chat features).
        # Default None -> the ffn is called with None, i.e. the EXACT training path.
        h, _ = self.n1(x, want_info=True)
        a, axr = self.attention(h, pos0, latbank, base, want_xray, ablate_heads, ablate_slots,
                                bank_get=bank_get)
        if ablate_heads is not None:
            for t, heads in (ablate_heads or {}).items():
                a = a.clone()
                if self.local:
                    hd = a.shape[-1] // N_HEADS
                    for hh in heads:
                        a[:, t, hh * hd:(hh + 1) * hd] = 0.0
                else:
                    a[:, t] = 0.0
        x1 = x + a
        h2, _ = self.n2(x1, want_info=True)
        f, fjr = self.ffn(h2, ablate_feats)
        x2 = x1 + f
        if want_xray:
            xray = fjr or {}
            xray.update({"attn": axr,
                         "delta_attn_norm": float(torch.linalg.norm(a[0, -1])),
                         "delta_ffn_norm": float(torch.linalg.norm(f[0, -1])),
                         "attn_share": float(torch.linalg.norm(a[0, -1]) / (torch.linalg.norm(x[0, -1]) + 1e-9)),
                         "ffn_share": float(torch.linalg.norm(f[0, -1]) / (torch.linalg.norm(x[0, -1]) + 1e-9))})
            return x2, xray
        return x2, None


def _ctx_blk_fwd(blk, h, lat0, want_xray):
    return blk(h, 0, lat0, base=BASE, want_xray=want_xray)


class GlassNetCtx(nn.Module):
    def __init__(self, vocab, size="1M"):
        super().__init__()
        cfg = dict(CONFIGS[size])
        _kov = os.environ.get("GLASSNET_TOPK")            # 2026-12-29: top-k width override (k=2048 glass arm)
        if _kov:
            cfg["k"] = int(_kov)
            print("[GLASSNET_TOPK] top-k override %s -> %d (only the feature cap changes)" % (_kov, cfg["k"]))
        self.size, self.d = size, cfg["d"]
        self.n_layers, self.n_local = cfg["n_layers"], cfg["n_local"]
        self.emb = nn.Embedding(vocab, cfg["d"])
        nn.init.normal_(self.emb.weight, std=0.02)               # GPT-style init; N(0,1) + tied head
        self.blocks = nn.ModuleList([CtxBlock(cfg["d"], cfg["f"], cfg["k"], li < cfg["n_local"])   # makes CE~0 (copy shortcut)
                                     for li in range(cfg["n_layers"])])
        self.w_lat = nn.Linear(cfg["d"], LATENT, bias=False)
        self.w_lat_norm = RMSNorm(cfg["d"])
        self.final_norm = RMSNorm(cfg["d"])
        self.head = nn.Linear(cfg["d"], vocab, bias=False)
        self.head.weight = self.emb.weight

    def params_m(self):
        return sum(p.numel() for p in self.parameters()) / 1e6

    def local_kv_bytes(self):
        return self.n_local * 2 * self.d * 2 * WINDOW

    def forward_train(self, idx, want_xray=False, ablate_feats=None):
        """Training path: windows <= 1024; latents from post-local stack; causal global attn.
        ablate_feats (2026-12-28, default None = the training path exactly):
            {layer_index: {t: feature ids}} - switch those GlassLayer features OFF at those
            positions so the X-ray's "because of feature #id" claim can be causally tested."""
        B, T = idx.shape
        h = self.emb(idx)
        xrays = [None] * self.n_layers
        af = ablate_feats or {}
        for li, blk in enumerate(self.blocks):
            if blk.local:
                h, xr = blk(h, 0, want_xray=want_xray, ablate_feats=af.get(li))
                xrays[li] = xr
        lat = self.w_lat(self.w_lat_norm(h)).to(torch.float16)
        ckpt_global = T > 2048                     # recompute global blocks in backward: activations
        # FIX 2026-12-20: lat[0] shared row 0's latent bank with EVERY batch row in the
        # global layers (batch mixing bug: rows 1..B-1 attended row 0's memory).
        # B>1 now passes the full per-row bank (B,T,512) - attention handles dim==3.
        bank_in = lat[0] if lat.shape[0] == 1 else lat
        for li, blk in enumerate(self.blocks):     # activations O(T*F) saved -> O(T*F/BLOCKS); enables 19,681-token chapters
            if not blk.local:
                if ckpt_global and li not in af:
                    h, xr = torch.utils.checkpoint.checkpoint(
                        _ctx_blk_fwd, blk, h, bank_in, want_xray, use_reentrant=False)
                else:
                    h, xr = blk(h, 0, bank_in, want_xray=want_xray, ablate_feats=af.get(li))
                xrays[li] = xr
        hn, ni = self.final_norm(h, want_info=True)
        logits = self.head(hn)
        if want_xray:
            rms_last = float(ni["rms"].reshape(-1)[-1])
            xrays.append({"logit_dims": (self.head.weight.float() * (ni["gamma"] / rms_last)).detach(),
                          "latents": lat.detach(), "h_last": hn[0, -1].detach(),
                          "emb_norm": float(torch.linalg.norm(self.emb(idx)[0, -1]))})
        return logits, xrays


class GlassNetStream:
    """Streaming state with System-RAM tiered KV:
    - lat_ram: CPU pinned (capacity x 512 fp16 = 1,024 B/token) - the FULL bank, no software ceiling.
    - lat: GPU hot window (KEEP_GPU tokens); older blocks live only in RAM and are fetched
      per 4,096-slot attention chunk (H2D ~4 MiB/chunk). Context length is RAM-bound only."""
    GPU_KEEP = 1_200_000          # ~1.2 GiB fp16 hot window; VRAM stays under 5 GB with weights

    def __init__(self, model, capacity=MAX_CTX - HEADROOM, device=DEV, ntk=True, gpu_keep=None):
        self.m = model.to(device)
        self.m.eval()
        self.dev = device
        self.n = 0
        self.capacity = capacity
        # ROPE BASE FIX (2026-12-15, root cause of cross-stream generation incoherence):
        # the old ntk scaling made ntk_base depend on THIS STREAM'S capacity, so every
        # differently-sized stream (ingest vs teacher-forced reference vs another chat)
        # rotated positions with a DIFFERENT base -> the trained weights saw a different
        # geometry every call and free-running collapsed. Positions were always exact and
        # monotonic; the base was not. One FIXED base everywhere (matches the ~1,024-token
        # chat-example training distribution); the per-capacity scaling is retired.
        self.ntk_base = BASE
        keep = min(self.GPU_KEEP, capacity) if gpu_keep is None else min(gpu_keep, capacity)
        self.gpu_keep = keep
        self.gpu_start = 0
        try:
            self.lat_ram = torch.zeros(capacity, LATENT, dtype=torch.float16, pin_memory=True)
        except Exception:
            self.lat_ram = torch.zeros(capacity, LATENT, dtype=torch.float16)
        self.lat = torch.zeros(keep, LATENT, dtype=torch.float16, device=device)
        d = model.d
        # 2026-12-31: fp32 ring (was float16): the fp16 rounding of the STREAM ring changed the
        # local-block output by 0.0248 and, through the top-k feature selection, the answer logit
        # by 10.1 vs BatchCached on the same prompt ('The ...' vs 'It'). WINDOW*4*192*4B = 3 MB/layer.
        self.kbuf = [torch.zeros(WINDOW, N_HEADS, d // N_HEADS, dtype=torch.float32, device=device)
                     for _ in range(model.n_local)]
        self.vbuf = [torch.zeros_like(kk) for kk in self.kbuf]

    def _write_lat(self, pos0, lat_new):
        """lat_new: (T,512) fp16 (GPU). RAM tier always gets it; GPU keeps the hot tail."""
        T = lat_new.shape[0]
        self.lat_ram[pos0:pos0 + T] = lat_new.to("cpu", non_blocking=True)
        if pos0 + T > self.gpu_start + self.gpu_keep:              # slide the hot window forward
            self.gpu_start = max(0, pos0 + T - self.gpu_keep)
            self.lat.copy_(self.lat_ram[self.gpu_start:self.gpu_start + self.gpu_keep].to(self.dev))
        end = min(pos0 + T, self.gpu_start + self.gpu_keep)
        lo = max(pos0, self.gpu_start)
        if end > lo:
            self.lat[lo - self.gpu_start:end - self.gpu_start] = lat_new[lo - pos0:end - pos0]

    def _bank(self, c0, c1):
        if c0 >= self.gpu_start:
            return self.lat[c0 - self.gpu_start:c1 - self.gpu_start]
        return self.lat_ram[c0:c1].to(self.dev, non_blocking=True)

    def bytes_report(self):
        lat_b = self.n * LAT_BYTES_PER_TOKEN
        loc_b = self.m.local_kv_bytes()
        return {"tokens": self.n, "latent_bytes": lat_b,
                "latent_bytes_per_token": LAT_BYTES_PER_TOKEN,
                "local_window_bytes": loc_b, "total_kv_bytes": lat_b + loc_b,
                "total_kv_gib": round((lat_b + loc_b) / 2**30, 3),
                "gpu_hot_tokens": self.gpu_keep, "headroom_left": self.capacity - self.n}

    def _run_local(self, li, h, pos0, T, ablate_heads=None):
        """Local attention vs the ring buffer (last WINDOW tokens), then update the buffer.
        Keys are rotated FULL-dim at write time (baked, one position per key)."""
        B, _, d = h.shape
        blk = self.m.blocks[li]
        # 2026-12-31 FIX: the streaming path must run the same block as training and as
        # BatchCached: n1 -> attention -> residual -> n2 -> ffn -> residual. It used qkv(h)
        # with NO n1 and never ran the FFN, so every local block in chat/ingest was wrong
        # (the chat loop answered 'ssssssss((((' where sample_rows answered 'It is 4.').
        hn_, _ = blk.n1(h, want_info=True)
        q, k, v = blk.qkv(hn_).chunk(3, dim=-1)
        c, s = cs(pos0, T, d, self.ntk_base, self.dev)
        q = _rope(q, c, s)
        k = _rope(k, c, s)
        q = q.view(B, T, N_HEADS, blk.hd_l).transpose(1, 2)
        k = k.view(B, T, N_HEADS, blk.hd_l).transpose(1, 2)
        v = v.view(B, T, N_HEADS, blk.hd_l).transpose(1, 2)
        # ---- TILED query blocks vs the ring window (cross-chunk keys preserved) ----
        # 2026-12-31 (audit D1): the ring is READ FIRST and WRITTEN AFTER, and the key range
        # starts at (pos0 + t0 - WINDOW + 1), so no position is ever read twice. Before: the
        # ring was overwritten with the new chunk BEFORE attention (causal leak for T>1 that
        # crosses the window: measured 2.48e-2 in ingest(200)+prompt(60)) and the key range
        # had length WINDOW+1 (token pos0 counted twice at T=1, pos0>=WINDOW: dlogit 1.44e-2).
        TILE = 512
        outs = []
        for t0 in range(0, T, TILE):
            t1 = min(t0 + TILE, T)
            k0_abs = max(0, pos0 + t0 - WINDOW + 1)
            wpos = torch.arange(k0_abs, pos0 + t1, device=self.dev)
            n_prev = int((wpos < pos0).sum())
            kk = torch.empty(wpos.numel(), N_HEADS, blk.hd_l, device=self.dev, dtype=torch.float32)
            vv = torch.empty_like(kk)
            if n_prev:
                prev_slots = wpos[:n_prev] % WINDOW
                kk[:n_prev] = self.kbuf[li][prev_slots].float()      # old tokens, already rotated
                vv[:n_prev] = self.vbuf[li][prev_slots].float()
            kk[n_prev:] = k[0, :, :t1].permute(1, 0, 2).float()      # this chunk (t1, H, hd)
            vv[n_prev:] = v[0, :, :t1].permute(1, 0, 2).float()
            q_blk = q[:, :, t0:t1].float()
            sc = q_blk @ kk.permute(1, 2, 0).unsqueeze(0) / math.sqrt(blk.hd_l)  # (1,H,tile,K)
            qpos = pos0 + torch.arange(t0, t1, device=self.dev)
            valid = (wpos[None, :] <= qpos[:, None]) & ((qpos[:, None] - wpos[None, :]) < WINDOW)
            sc = sc.masked_fill(~valid[None, None], float("-inf"))
            probs = torch.softmax(sc, -1)
            outs.append((probs @ vv.permute(1, 0, 2).unsqueeze(0)).transpose(1, 2)
                        .reshape(B, t1 - t0, d).to(h.dtype))
        # commit this chunk to the ring AFTER the read (only the last WINDOW tokens can survive)
        for j in range(max(0, T - WINDOW), T):
            p = (pos0 + j) % WINDOW
            self.kbuf[li][p] = k[0, :, j].float()
            self.vbuf[li][p] = v[0, :, j].float()
        att = torch.cat(outs, dim=1)
        a = blk.proj(att)
        if ablate_heads is not None:
            # 2026-12-31 (audit D4, 2nd pass): zero the ablated heads on `a` (AFTER the output
            # projection), exactly like CtxBlock.forward:253-256 - zeroing `att` before proj
            # still leaked through the mixed projection (diff 0.427).
            for t, heads in (ablate_heads or {}).items():
                for hh in heads:
                    a[:, t, hh * blk.hd_l:(hh + 1) * blk.hd_l] = 0.0
        # 2026-12-31 FIX (same bug as n1 above): the caller does h = h + _run_local(...), so
        # this must return the whole block delta = attention + FFN, exactly like CtxBlock.forward.
        x1 = h + a
        h2, _ = blk.n2(x1, want_info=True)
        f, _ = blk.ffn(h2, None)
        return a + f

    @torch.no_grad()
    def ingest_latents(self, slots):
        """Multimodal entry: raw (n,512) fp16 latents (from Vision/Audio projectors) stream
        into the SAME bank, same 1,024 B/token law, no text round-trip. n tokens added."""
        import torch as _t
        lat = _t.as_tensor(slots, device=self.dev).to(_t.float16)
        n = lat.shape[0]
        assert self.n + n <= self.capacity, "CONTEXT OVERFLOW"
        for c0 in range(0, n, 512):
            self._write_lat(self.n + c0, lat[c0:c0 + 512])
        self.n += n
        return n

    @torch.no_grad()          # 2026-12-31: ingest built an autograd graph per 512-token chunk and
                              # never freed it -> RSS grew ~185 MB per 512 tokens (+1050 MB for
                              # 2,048 tokens measured; latent bank grew 2.10 MB). no_grad keeps the
                              # 1,024 B/token law honest.
    def ingest(self, ids, verbose_every=200000):
        m = self.m
        CH = 512
        for c0 in range(0, len(ids), CH):
            chunk = torch.tensor(ids[c0:c0 + CH], dtype=torch.long, device=self.dev)
            T = len(chunk)
            pos0 = self.n
            assert pos0 + T <= self.capacity, "CONTEXT OVERFLOW - 100K headroom violated"
            h = m.emb(chunk.unsqueeze(0))
            for li in range(m.n_local):
                h = h + self._run_local(li, h, pos0, T)
            lat = m.w_lat(m.w_lat_norm(h))[0].to(torch.float16)      # (T,512) per-token latents
            self._write_lat(pos0, lat)
            for li in range(m.n_local, m.n_layers):
                # 2026-12-31 FIX: CtxBlock.forward returns the full updated hidden (x + a + f),
                # not a delta - the old 'h = h + blocks[li](h)[0]' doubled the residual.
                h = m.blocks[li](h, pos0, None, base=self.ntk_base,
                                 bank_get=self._bank)[0]
            self.n += T
            if verbose_every and (self.n // CH) % (verbose_every // CH) == 0:
                r = self.bytes_report()
                print("    ingest %d tok | total KV %.2f GiB" % (self.n, r["total_kv_gib"]))

    @torch.no_grad()
    def answer(self, prompt_ids, max_new=24, ablate_slots=None, ablate_heads=None, want_xray=False,
               temperature=0.0, rep_penalty=1.0, max_new_cap=512):
        """Answer over the ingested history. The prompt is pre-filled (its latents are committed
        to the bank so follow-ups see it); generation continues the same way.
        Per-turn output cap: max_new is clamped to <= 512 (spec). temperature>0 -> sampled
        decoding with rep_penalty applied over the recent window; a hard repeat-breaker stops
        babble loops by forcing EOS when the last 8 tokens repeat as an 8-cycle."""
        max_new = min(int(max_new), int(max_new_cap))
        m = self.m
        x = torch.tensor(prompt_ids, dtype=torch.long, device=self.dev)
        T = len(x)
        pos0 = self.n
        h = m.emb(x.unsqueeze(0))
        xrays = {}
        for li in range(m.n_local):
            h = h + self._run_local(li, h, pos0, T, ablate_heads=ablate_heads if li == 0 else None)
        lat_new = m.w_lat(m.w_lat_norm(h))[0].to(torch.float16)  # (T,512) per-token latents
        self._write_lat(pos0, lat_new)
        n_after_prompt = pos0 + T
        for li in range(m.n_local, m.n_layers):
            blk = m.blocks[li]
            # 2026-12-31 (audit D3): take the xray from THIS call. Before, the xray came from a
            # second blk(h, ...) call on the already-updated h -> the xray described the block
            # applied twice (delta_attn_norm 2.794 vs the true 2.804).
            h, xr_blk = blk(h, pos0, None, base=self.ntk_base, want_xray=want_xray,
                            ablate_heads=ablate_heads if li == m.n_layers - 1 else None,
                            ablate_slots=ablate_slots, bank_get=self._bank)
            if want_xray:
                xrays[li] = xr_blk
        gen = []
        step = 0
        while step < max_new:
            hn = m.final_norm(h)[0]
            last = m.head(hn)[-1].float()
            if rep_penalty != 1.0 and gen:
                recent = set(gen[-24:])
                for rid in recent:
                    last[rid] = last[rid] / rep_penalty if last[rid] > 0 else last[rid] * rep_penalty
            if temperature and temperature > 0.0:
                pr = torch.softmax(last / temperature, -1)
                nt = int(torch.multinomial(pr, 1))
            else:
                nt = int(last.argmax())
            gen.append(nt)
            if len(gen) >= 16 and gen[-8:] == gen[-16:-8]:
                break                  # repeat-breaker: 8-token cycle -> stop (that token is
                                       # never processed and never counts toward self.n)
            hnew = m.emb(torch.tensor([[nt]], device=self.dev))
            for li in range(m.n_local):
                hnew = hnew + self._run_local(li, hnew, pos0 + T + step, 1)
            lat1 = m.w_lat(m.w_lat_norm(hnew))[0].to(torch.float16)
            self._write_lat(pos0 + T + step, lat1)
            for li in range(m.n_local, m.n_layers):
                hnew = m.blocks[li](hnew, pos0 + T + step, None, base=self.ntk_base,
                                    bank_get=self._bank)[0]          # full state, not delta
            h = hnew
            step += 1
            if nt == 2:
                # 2026-12-31 FIX: the <eos> latent IS written (training writes it too). Before,
                # self.n counted the eos slot but its latent was never written -> a zero slot in
                # the bank and shifted positions, and the next turn re-answered the old question.
                break
        self.n = n_after_prompt + step
        if want_xray:
            xrays["gen_ids"] = gen
        return gen, xrays, self.bytes_report()


def stream_train_step(model, stream, chunk_ids, targets, loss_mask, opt=None,
                      local_hide=None, scaler=None, ret_out=False):
    """ONE 512-token chunk of a WHOLE-EXAMPLE streaming training pass (WITH grad).
    Past bank latents are detached fixed memory (System-RAM tiered); the CURRENT chunk's
    latents carry gradient through both the reading and the writing path. Zero truncation:
    the caller walks the entire example chunk by chunk. local_hide: key positions the
    LOCAL window must not see (anti-cheat - recall must come from the latent bank).
    Returns (loss_value, aux) and performs backward; caller does opt.step()."""
    m = model
    dev = stream.dev
    x = torch.tensor(chunk_ids, dtype=torch.long, device=dev).unsqueeze(0)
    y = torch.tensor(targets, dtype=torch.long, device=dev)
    mask = torch.tensor(loss_mask, dtype=torch.float32, device=dev)
    T = x.shape[1]
    pos0 = stream.n
    h = m.emb(x)
    for li in range(m.n_local):
        blk = m.blocks[li]
        # 2026-12-31 FIX (same bug class as GlassNetStream._run_local): the local block was run as
        # qkv(h) with NO n1 RMSNorm and NO FFN - it must match CtxBlock.forward exactly:
        # n1 -> attention -> residual -> n2 -> ffn -> residual.
        hn1_, _ = blk.n1(h, want_info=True)
        q, k, v = blk.qkv(hn1_).chunk(3, dim=-1)
        c, s = cs(pos0, T, m.d, BASE, dev)
        q = _rope(q, c, s)
        k = _rope(k, c, s)
        q = q.view(1, T, N_HEADS, blk.hd_l).transpose(1, 2)
        k = k.view(1, T, N_HEADS, blk.hd_l).transpose(1, 2)
        v = v.view(1, T, N_HEADS, blk.hd_l).transpose(1, 2)
        sc = q @ k.transpose(-1, -2) / math.sqrt(blk.hd_l)
        qpos = torch.arange(pos0, pos0 + T, device=dev)[:, None]
        kpos = qpos.t()
        keep = (kpos <= qpos) & (qpos - kpos < WINDOW)
        sc = sc.masked_fill(~keep[None, None], float("-inf"))
        if local_hide:
            hide_t = torch.as_tensor(sorted(local_hide), device=dev)
            diag = sc[:, :, hide_t, hide_t].clone()      # 2026-12-31 (audit D5): keep the true
            sc[:, :, :, hide_t] = float("-inf")          # self-logit q_t.k_t/sqrt(hd)
            sc[:, :, hide_t, hide_t] = diag              # hidden keys still see THEMSELVES
        att = torch.softmax(sc, -1) @ v
        a = blk.proj(att.transpose(1, 2).reshape(1, T, m.d))
        x1 = h + a
        h2_, _ = blk.n2(x1, want_info=True)
        f_, _ = blk.ffn(h2_, None)
        h = x1 + f_
    lat_new = m.w_lat(m.w_lat_norm(h)).to(torch.float16)          # (1,T,512) WITH grad
    lat2d = lat_new[0]                                            # (T,512)
    stream._write_lat(pos0, lat2d.detach())
    past = stream._bank(0, pos0).detach() if pos0 > 0 else lat2d[:0]
    bank = torch.cat([past, lat2d], dim=0)                        # read: past (fixed) + current (grad)
    aux = {}
    for li in range(m.n_local, m.n_layers):
        h, xr = m.blocks[li](h, pos0, bank, base=stream.ntk_base)
        if xr is not None:
            aux["xray_%d" % li] = xr
    hn = m.final_norm(h)
    logits = m.head(hn)[0]                                        # (T,V) with grad
    import torch.nn.functional as F
    ls = F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), y, reduction="none")
    denom = mask.sum().clamp_min(1.0)
    loss = (ls * mask).sum() / denom
    loss.backward()
    stream.n += T
    if ret_out:
        aux["logits_last"] = logits[-1].detach()
        aux["h_last"] = hn[0, -1].detach()
    return float(loss.detach()), aux
