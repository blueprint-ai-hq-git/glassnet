#!/usr/bin/env python3
"""train_moe_v3.py - From-scratch trainer for GlassNet MoE v3 (b15 / b08 / small / smoke).

Public, steering-free trainer for glassnet_moe_v3.GlassMoE using the existing
Offload class:
  - Shared params (emb/tied head, norms, attention, routers) live on device in fp32.
  - Expert matrices (fc1/fc2) live in Offload.host as pinned CPU fp16 (regular CPU
    fp16 when running CPU-only with CUDA_VISIBLE_DEVICES="").
  - Active experts are gathered one at a time to GPU fp32 per step via Offload.gather
    (enforcing GLASSNET_V3_VRAM_CAP_GIB, default 4.5 GiB, always <= 5.0 GiB).
  - Backward recomputes one active expert at a time in fp32 and writes the SGD
    update back immediately (unbiased stochastic rounding into fp16 host, or exact
    CPU fp32 masters when --master-fp32 is set).
  - Default optimizer: SGD with NO momentum (documented 6 GB VRAM recipe). Optional
    --opt adamw-shared runs AdamW on the tiny shared params only.
  - Optional --amp enables torch.amp.autocast("cuda", dtype=torch.float16).
    NO bfloat16 anywhere.
  - ZERO steering / switch / ablation code. Router decisions and X-Ray stay read-only.

Examples:
  # CPU dry-run (smoke preset, 3 steps, no save)
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES="" \
      /home/yahya/hermes-env/bin/python -u train_moe_v3.py --dry-run

  # GPU smoke (10 real steps on CUDA with chosen preset, no save)
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
      /home/yahya/hermes-env/bin/python -u train_moe_v3.py --preset b15 --gpu-smoke

  # Full run
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
      /home/yahya/hermes-env/bin/python -u train_moe_v3.py --preset b15 --steps 2000 --lr 1e-4
"""
import argparse
import json
import math
import os
import signal
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bpe import BPETokenizer
from glassnet_moe_v3 import BASE, Cfg, GlassMoE, Offload, apply_rope, lm_loss, rope_cs

DEFAULT_OUT = "lens/runs/roll-MOE-V3B15-2B"
DEFAULT_POOL = "data/poolDIST/pool.jsonl"
DEFAULT_TOKENIZER = "data/chat/tokenizer.json"
DEFAULT_LOG = "part2/runs/moe_b15_train.log"
DEFAULT_VRAM_CAP_GIB = 4.5
HARD_VRAM_LIMIT_GIB = 5.0
LOG_EVERY = 25
VAL_EVERY = 100
CK_EVERY = 100
VAL_TAIL_ROWS = 16
EOS_ID = 2


# ------------------------------------------------------------ atomic I/O
def atomic_torch_save(obj, path):
    """Write .tmp then os.replace so a short write never corrupts an existing ckpt."""
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp = path + ".tmp"
    try:
        torch.save(obj, tmp)
        os.replace(tmp, path)
    except Exception:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise


def append_log(log_path, line):
    print(line, flush=True)
    if not log_path:
        return
    parent = os.path.dirname(os.path.abspath(log_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def append_jsonl(path, obj):
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj) + "\n")


# ------------------------------------------------------------ rounding / VRAM
def resolve_vram_cap_gib():
    env_val = os.environ.get("GLASSNET_V3_VRAM_CAP_GIB")
    cap = float(env_val) if env_val is not None and env_val.strip() != "" else DEFAULT_VRAM_CAP_GIB
    assert 0.0 < cap <= HARD_VRAM_LIMIT_GIB, (
        "VRAM cap %.2f GiB must be in (0, %.2f] GiB" % (cap, HARD_VRAM_LIMIT_GIB)
    )
    return cap


def vram_alloc_gib():
    if torch.cuda.is_available():
        return torch.cuda.memory_allocated() / float(2 ** 30)
    return 0.0


def vram_peak_gib():
    if torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / float(2 ** 30)
    return 0.0


def assert_vram_under_cap(cap_gib, label=""):
    if not torch.cuda.is_available():
        return 0.0
    used = vram_alloc_gib()
    peak = vram_peak_gib()
    tag = (" [%s]" % label) if label else ""
    assert used <= cap_gib, "VRAM alloc cap exceeded%s: %.3f GiB > %.2f GiB" % (tag, used, cap_gib)
    assert peak <= HARD_VRAM_LIMIT_GIB, (
        "VRAM hard limit exceeded%s: peak %.3f GiB > %.2f GiB" % (tag, peak, HARD_VRAM_LIMIT_GIB)
    )
    return used


def stochastic_round_to_fp16(w_fp32):
    """Unbiased stochastic rounding fp32 -> fp16 so small SGD updates never stagnate."""
    w_f16 = w_fp32.to(torch.float16)
    w_back = w_f16.float()
    diff = w_fp32 - w_back
    pos_inf = torch.tensor(float("inf"), device=w_fp32.device, dtype=torch.float16)
    neg_inf = torch.tensor(float("-inf"), device=w_fp32.device, dtype=torch.float16)
    target = torch.where(diff >= 0, pos_inf, neg_inf)
    w_adj = torch.nextafter(w_f16, target)
    step = (w_adj.float() - w_back).abs()
    finite_step = torch.isfinite(step) & (step > 0)
    prob = torch.where(
        finite_step,
        (diff.abs() / step.clamp_min(1e-30)).clamp(0.0, 1.0),
        torch.zeros_like(diff),
    )
    flip = (torch.rand_like(prob) < prob) & finite_step
    return torch.where(flip, w_adj, w_f16)


def check_model_laws(cfg, model=None, offload=None):
    """Verify locked architecture laws: mult-of-8 dims, no bfloat16."""
    for name in ("d", "n_experts", "mem_ffn", "gen_ffn"):
        v = getattr(cfg, name)
        assert v % 8 == 0, "law violation: %s=%d is not a multiple of 8" % (name, v)
    if model is not None:
        for n, p in model.named_parameters():
            assert p.dtype != torch.bfloat16, "law violation: bfloat16 param %s" % n
    if offload is not None:
        for k, t in offload.host.items():
            assert t.dtype == torch.float16, "expected fp16 host tensor for %s, got %s" % (k, t.dtype)


# ------------------------------------------------------------ expert keys / init
def expert_keys(li, ei):
    return "%d.%d.fc1" % (li, ei), "%d.%d.fc2" % (li, ei)


def _init_linear_weight(out_dim, in_dim, device="cpu", dtype=torch.float32):
    w = torch.empty((out_dim, in_dim), device=device, dtype=dtype)
    if dtype == torch.float16:
        bound = 1.0 / math.sqrt(max(1, in_dim))
        w.uniform_(-bound, bound)
    else:
        nn.init.kaiming_uniform_(w, a=math.sqrt(5))
    return w


def stage_host_tensor(offload, key, w_fp32):
    """Use Offload.stage (pinned CPU fp16) when CUDA is available, else plain CPU fp16."""
    if torch.cuda.is_available():
        return offload.stage(key, w_fp32)
    t = w_fp32.detach().to("cpu", dtype=torch.float16)
    offload.host[key] = t
    return t


def _materialize_module_param(mod, name, device, init_fn):
    old = getattr(mod, name)
    w = init_fn(tuple(old.shape), device)
    p = nn.Parameter(w, requires_grad=True)
    setattr(mod, name, p)
    return p


def build_offloaded_model(cfg, device, cap_gib, seed=31, master_fp32=False):
    """Instantiate GlassMoE(cfg) without spiking CPU RAM or GPU VRAM.

    Creates the model skeleton on meta device (exact architecture + exact n_params()),
    materializes shared params directly on `device` in fp32, and initializes + stages
    each expert one matrix at a time into Offload.host as pinned CPU fp16.
    """
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    with torch.device("meta"):
        model = GlassMoE(cfg)

    exact_n_params = model.n_params()
    offload = Offload(cap_gib=cap_gib)
    masters = {} if master_fp32 else None

    # 1. Materialize shared parameters on device in fp32 (keep tied head.weight is emb.weight)
    emb_p = _materialize_module_param(
        model.emb, "weight", device,
        lambda shape, dev: nn.init.normal_(torch.empty(shape, device=dev, dtype=torch.float32), std=0.02),
    )
    model.head.weight = emb_p
    _materialize_module_param(
        model.norm, "w", device,
        lambda shape, dev: torch.ones(shape, device=dev, dtype=torch.float32),
    )
    for blk in model.blocks:
        _materialize_module_param(
            blk.n1, "w", device,
            lambda shape, dev: torch.ones(shape, device=dev, dtype=torch.float32),
        )
        _materialize_module_param(
            blk.n2, "w", device,
            lambda shape, dev: torch.ones(shape, device=dev, dtype=torch.float32),
        )
        _materialize_module_param(
            blk.attn.qkv, "weight", device,
            lambda shape, dev: _init_linear_weight(shape[0], shape[1], dev, torch.float32),
        )
        _materialize_module_param(
            blk.attn.proj, "weight", device,
            lambda shape, dev: _init_linear_weight(shape[0], shape[1], dev, torch.float32),
        )
        _materialize_module_param(
            blk.moe.router.gate, "weight", device,
            lambda shape, dev: _init_linear_weight(shape[0], shape[1], dev, torch.float32),
        )
        blk.moe.offload = offload

    # 2. Stage expert weights one matrix at a time -> pinned CPU fp16 (zero fp32 RAM spike)
    expert_param_count = 0
    for li, blk in enumerate(model.blocks):
        for ei, ex in enumerate(blk.moe.experts):
            k1, k2 = expert_keys(li, ei)
            s1 = tuple(ex.fc1.weight.shape)
            s2 = tuple(ex.fc2.weight.shape)
            w1 = _init_linear_weight(s1[0], s1[1], device="cpu", dtype=torch.float32)
            stage_host_tensor(offload, k1, w1)
            if masters is not None:
                masters[k1] = w1
            else:
                del w1
            w2 = _init_linear_weight(s2[0], s2[1], device="cpu", dtype=torch.float32)
            stage_host_tensor(offload, k2, w2)
            if masters is not None:
                masters[k2] = w2
            else:
                del w2
            expert_param_count += (s1[0] * s1[1]) + (s2[0] * s2[1])

    shared_params = [p for p in model.parameters() if not p.is_meta]
    shared_param_count = sum(p.numel() for p in shared_params)
    assert shared_param_count + expert_param_count == exact_n_params, (
        "param accounting mismatch: %d + %d != %d"
        % (shared_param_count, expert_param_count, exact_n_params)
    )
    assert model.head.weight is model.emb.weight, "tied head broken"
    check_model_laws(cfg, model, offload)
    return model, offload, masters, shared_params, exact_n_params, shared_param_count, expert_param_count


def build_resident_model(cfg, device, seed=31, shared_fp32=False):
    """Instantiate GlassMoE(cfg) directly on `device` in fp16 (no Offload).

    Uses a meta skeleton so no fp32 full-model copy ever spikes CPU RAM or VRAM.
    When shared_fp32=True, only the small shared params stay in fp32 while all
    expert matrices live in fp16. Tracks progress for clear OOM diagnostics.
    """
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    with torch.device("meta"):
        model = GlassMoE(cfg)

    exact_n_params = model.n_params()
    s_dtype = torch.float32 if shared_fp32 else torch.float16
    e_dtype = torch.float16
    progress = {
        "phase": "shared",
        "layers_done": 0,
        "experts_done": 0,
        "params_allocated": 0,
        "n_layers": len(model.blocks),
        "n_experts_per_layer": cfg.n_experts,
        "exact_n_params": exact_n_params,
    }

    try:
        emb_p = _materialize_module_param(
            model.emb, "weight", device,
            lambda shape, dev: nn.init.normal_(torch.empty(shape, device=dev, dtype=s_dtype), std=0.02),
        )
        model.head.weight = emb_p
        progress["params_allocated"] += emb_p.numel()

        p_norm = _materialize_module_param(
            model.norm, "w", device,
            lambda shape, dev: torch.ones(shape, device=dev, dtype=s_dtype),
        )
        progress["params_allocated"] += p_norm.numel()

        for blk in model.blocks:
            for mod, name, fn in (
                (blk.n1, "w", lambda sh, dev: torch.ones(sh, device=dev, dtype=s_dtype)),
                (blk.n2, "w", lambda sh, dev: torch.ones(sh, device=dev, dtype=s_dtype)),
                (blk.attn.qkv, "weight", lambda sh, dev: _init_linear_weight(sh[0], sh[1], dev, s_dtype)),
                (blk.attn.proj, "weight", lambda sh, dev: _init_linear_weight(sh[0], sh[1], dev, s_dtype)),
                (blk.moe.router.gate, "weight", lambda sh, dev: _init_linear_weight(sh[0], sh[1], dev, s_dtype)),
            ):
                p = _materialize_module_param(mod, name, device, fn)
                progress["params_allocated"] += p.numel()
            blk.moe.offload = None

        shared_params = [p for p in model.parameters() if not p.is_meta]
        shared_param_count = sum(p.numel() for p in shared_params)
        progress["phase"] = "experts"

        expert_param_count = 0
        for li, blk in enumerate(model.blocks):
            for ei, ex in enumerate(blk.moe.experts):
                p1 = _materialize_module_param(
                    ex.fc1, "weight", device,
                    lambda sh, dev: _init_linear_weight(sh[0], sh[1], dev, e_dtype),
                )
                progress["params_allocated"] += p1.numel()
                expert_param_count += p1.numel()
                p2 = _materialize_module_param(
                    ex.fc2, "weight", device,
                    lambda sh, dev: _init_linear_weight(sh[0], sh[1], dev, e_dtype),
                )
                progress["params_allocated"] += p2.numel()
                expert_param_count += p2.numel()
                progress["experts_done"] += 1
            progress["layers_done"] = li + 1
    except Exception as exc:
        exc._glassnet_build_progress = progress
        raise

    all_params = [p for p in model.parameters() if not p.is_meta]
    assert shared_param_count + expert_param_count == exact_n_params, (
        "param accounting mismatch: %d + %d != %d"
        % (shared_param_count, expert_param_count, exact_n_params)
    )
    assert model.head.weight is model.emb.weight, "tied head broken"
    check_model_laws(cfg, model, offload=None)
    return model, shared_params, all_params, exact_n_params, shared_param_count, expert_param_count


class _FP16StoredFP32Linear(torch.autograd.Function):
    """Store weight and saved activation in fp16; run GEMMs in fp32.

    On GPUs without Tensor Cores (e.g. GTX 1660 Super / TU116 SM 7.5), cuBLAS 13
    dispatches fp16 GEMMs to volta_fp16_s884gemm (~0.35-0.48 TFLOP/s), whereas
    fp32 GEMMs run at ~2.3-3.6 TFLOP/s (5x-11x faster). Keeping storage in fp16
    preserves the VRAM footprint while running compute in fp32.
    """

    @staticmethod
    def forward(ctx, x, weight, out_dtype):
        with torch.amp.autocast("cuda", enabled=False):
            out = F.linear(x.float(), weight.float())
        ctx.save_for_backward(x, weight)
        ctx.x_dtype = x.dtype
        ctx.w_dtype = weight.dtype
        return out if out.dtype == out_dtype else out.to(out_dtype)

    @staticmethod
    def backward(ctx, grad_out):
        x, weight = ctx.saved_tensors
        dx = dw = None
        with torch.amp.autocast("cuda", enabled=False):
            g_f = grad_out.float()
            if ctx.needs_input_grad[0]:
                dx = torch.matmul(g_f, weight.float()).to(ctx.x_dtype)
            if ctx.needs_input_grad[1]:
                g_2d = g_f.reshape(-1, g_f.shape[-1])
                x_2d = x.reshape(-1, x.shape[-1]).float()
                dw = torch.matmul(g_2d.t(), x_2d).to(ctx.w_dtype)
        return dx, dw, None


def _resident_linear(lin, x, out_dtype=None):
    w = lin.weight
    target_dtype = x.dtype if out_dtype is None else out_dtype
    if x.is_cuda and w.dtype == torch.float16:
        return _FP16StoredFP32Linear.apply(x, w, target_dtype)
    if x.is_cuda:
        with torch.amp.autocast("cuda", enabled=False):
            out = F.linear(x.float(), w.float())
        return out if out.dtype == target_dtype else out.to(target_dtype)
    out = F.linear(x.to(w.dtype), w)
    return out if out.dtype == target_dtype else out.to(target_dtype)


def _resident_rmsnorm(norm, x):
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + norm.eps)
    return y.to(x.dtype) * norm.w.to(x.dtype)


def _resident_attn(attn, x, pos0=0, base=BASE, want_xray=False, use_amp=False):
    B, T, d = x.shape
    qkv = _resident_linear(attn.qkv, x)
    q, k, v = qkv.chunk(3, dim=-1)
    c, s = rope_cs(pos0, T, d, base, x.device)
    c, s = c.to(q.dtype), s.to(q.dtype)
    q, k = apply_rope(q, c, s), apply_rope(k, c, s)
    q = q.view(B, T, attn.n_heads, attn.hd).transpose(1, 2)
    k = k.view(B, T, attn.n_heads, attn.hd).transpose(1, 2)
    v = v.view(B, T, attn.n_heads, attn.hd).transpose(1, 2)
    if want_xray:
        if x.is_cuda:
            with torch.amp.autocast("cuda", enabled=False):
                sc = (q.float() @ k.float().transpose(-1, -2)) / math.sqrt(attn.hd)
                mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), 1)
                sc = sc.masked_fill(mask, float("-inf"))
                p = torch.softmax(sc, dim=-1)
                pv = (p @ v.float()).transpose(1, 2).reshape(B, T, d).to(x.dtype)
        else:
            sc = (q @ k.transpose(-1, -2)) / math.sqrt(attn.hd)
            mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), 1)
            sc = sc.masked_fill(mask, float("-inf"))
            p = torch.softmax(sc.float(), dim=-1).to(v.dtype)
            pv = (p @ v).transpose(1, 2).reshape(B, T, d)
        xray = {"attn_probs_last": p[:, :, -1].detach().cpu()}
    else:
        if x.is_cuda:
            with torch.amp.autocast("cuda", enabled=False):
                pv = F.scaled_dot_product_attention(
                    q.float(), k.float(), v.float(), is_causal=True
                ).transpose(1, 2).reshape(B, T, d).to(x.dtype)
        else:
            pv = F.scaled_dot_product_attention(
                q, k, v, is_causal=True
            ).transpose(1, 2).reshape(B, T, d).to(x.dtype)
        xray = None
    out = _resident_linear(attn.proj, pv)
    return out.to(x.dtype), xray


def _resident_moe_forward(moe, h, use_amp=False, want_xray=False):
    B, T, d = h.shape
    r_logits = _resident_linear(moe.router.gate, h, out_dtype=torch.float32)
    vals, idx = r_logits.topk(moe.top_k, dim=-1)
    gates = torch.softmax(vals.float(), dim=-1).to(h.dtype)
    xray = None
    if want_xray:
        xray = {
            "router_logits": r_logits.detach().cpu(),
            "chosen": idx.detach().cpu(),
            "gates": gates.detach().cpu(),
        }

    N = B * T
    K = moe.top_k
    E = len(moe.experts)
    h_flat = h.reshape(N, d)
    idx_1d = idx.reshape(-1)
    g_1d = gates.reshape(-1)
    order = idx_1d.argsort(stable=False)
    sorted_e = idx_1d.index_select(0, order)
    tok_ids = order // K
    # Single GPU->CPU sync per layer (instead of E per-expert nonzero().numel() syncs).
    counts = torch.bincount(sorted_e, minlength=E).tolist()
    x_sorted = h_flat.index_select(0, tok_ids)
    outs = []
    offset = 0
    for e, ex in enumerate(moe.experts):
        n_hit = counts[e]
        if n_hit == 0:
            continue
        x_sel = x_sorted.narrow(0, offset, n_hit)
        hid = F.gelu(_resident_linear(ex.fc1, x_sel))
        out = _resident_linear(ex.fc2, hid)
        outs.append(out.to(h_flat.dtype))
        offset += n_hit
    y_sorted = torch.cat(outs, dim=0) * g_1d.index_select(0, order).unsqueeze(-1)
    y_flat = torch.zeros_like(h_flat).index_add(0, tok_ids, y_sorted)
    if xray is not None:
        xray["expert_hits"] = counts
        xray["memorize_hits"] = sum(counts[: moe._n_mem])
        xray["generalize_hits"] = sum(counts[moe._n_mem:])
    return y_flat.view(B, T, d), xray


def _resident_block_forward(blk, h, use_amp=False, want_xray=False):
    a, axr = _resident_attn(blk.attn, _resident_rmsnorm(blk.n1, h), 0, BASE, want_xray, use_amp)
    h = h + a
    f, mxr = _resident_moe_forward(blk.moe, _resident_rmsnorm(blk.n2, h), use_amp, want_xray)
    h = h + f
    xray = {"attn": axr, "router": mxr} if want_xray else None
    return h, xray


def forward_resident(model, idx, use_amp=False, ckpt_blocks=True, want_xray=False):
    """Full causal LM forward with all params resident on device (no Offload.gather)."""
    h = model.emb(idx)
    xrs = []
    use_ckpt = ckpt_blocks and torch.is_grad_enabled() and h.requires_grad and (not want_xray)
    for blk in model.blocks:
        if use_ckpt:
            def _fn(h_in, _blk=blk):
                y, _ = _resident_block_forward(_blk, h_in, use_amp=use_amp, want_xray=False)
                return y
            h = grad_checkpoint(_fn, h, use_reentrant=False)
        else:
            h, xr = _resident_block_forward(blk, h, use_amp=use_amp, want_xray=want_xray)
            if want_xray:
                xrs.append(xr)
    hn = _resident_rmsnorm(model.norm, h)
    logits = _resident_linear(model.head, hn, out_dtype=torch.float32)
    xray = {"layers": xrs} if want_xray else None
    return logits, xray, 0


def _apply_expert_sgd_inplace(offload, key, w_fp32, dw_fp32, lr, grad_clip, masters):
    """Update a single expert matrix in-place on offload.host[key] (fp16) or masters[key]."""
    if not torch.isfinite(dw_fp32).all():
        return False
    if grad_clip is not None and grad_clip > 0.0:
        norm = float(dw_fp32.norm().item())
        if not math.isfinite(norm):
            return False
        if norm > grad_clip:
            dw_fp32 = dw_fp32 * (grad_clip / (norm + 1e-12))
    if masters is not None:
        m = masters[key]
        m.add_(dw_fp32.detach().to("cpu", dtype=torch.float32), alpha=-lr)
        offload.host[key].copy_(m.to(torch.float16), non_blocking=False)
    else:
        w_new = w_fp32 - lr * dw_fp32
        if not torch.isfinite(w_new).all():
            return False
        w_sr = stochastic_round_to_fp16(w_new)
        offload.host[key].copy_(w_sr.to("cpu"), non_blocking=False)
    return True


class _OffloadedExpertCall(torch.autograd.Function):
    """Gather one active expert fp16->fp32 for fwd/bwd; immediately release GPU memory."""

    @staticmethod
    def forward(ctx, h_sel, offload, key1, key2, lr, grad_clip, use_amp, masters, updated_set):
        dev = h_sel.device
        w1 = offload.gather(key1, dev)
        w2 = offload.gather(key2, dev)
        with torch.no_grad():
            if use_amp and h_sel.is_cuda:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    out = F.linear(F.gelu(F.linear(h_sel, w1)), w2)
                out = out.float()
            else:
                out = F.linear(F.gelu(F.linear(h_sel, w1)), w2)
        del w1, w2
        ctx.save_for_backward(h_sel.detach())
        ctx.offload = offload
        ctx.key1 = key1
        ctx.key2 = key2
        ctx.lr = lr
        ctx.grad_clip = grad_clip
        ctx.use_amp = use_amp
        ctx.masters = masters
        ctx.updated_set = updated_set
        return out

    @staticmethod
    def backward(ctx, grad_out):
        (h_sel,) = ctx.saved_tensors
        dev = h_sel.device
        offload = ctx.offload
        assert ctx.key1 not in ctx.updated_set, "double expert update hazard: %s" % ctx.key1
        w1 = offload.gather(ctx.key1, dev).detach().requires_grad_(True)
        w2 = offload.gather(ctx.key2, dev).detach().requires_grad_(True)
        h_req = h_sel.detach().requires_grad_(True)
        with torch.enable_grad():
            if ctx.use_amp and h_req.is_cuda:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    out = F.linear(F.gelu(F.linear(h_req, w1)), w2)
                out_f = out.float()
            else:
                out_f = F.linear(F.gelu(F.linear(h_req, w1)), w2)
            dh, dw1, dw2 = torch.autograd.grad(
                out_f, (h_req, w1, w2), grad_outputs=grad_out.float()
            )
        if ctx.lr is not None and ctx.lr > 0.0:
            _apply_expert_sgd_inplace(
                offload, ctx.key1, w1.detach(), dw1.detach(), ctx.lr, ctx.grad_clip, ctx.masters
            )
            _apply_expert_sgd_inplace(
                offload, ctx.key2, w2.detach(), dw2.detach(), ctx.lr, ctx.grad_clip, ctx.masters
            )
            ctx.updated_set.add(ctx.key1)
            ctx.updated_set.add(ctx.key2)
        del w1, w2, h_req, dw1, dw2, out_f
        return dh.to(h_sel.dtype), None, None, None, None, None, None, None, None


def _offloaded_moe_forward(moe, h, offload, lr, grad_clip, use_amp, masters, updated_set, want_xray):
    B, T, d = h.shape
    idx, gates, xray = moe.router(h, want_xray=want_xray)
    h_flat = h.reshape(B * T, d)
    idx_flat = idx.reshape(B * T, moe.top_k)
    g_flat = gates.reshape(B * T, moe.top_k)
    y_flat = torch.zeros_like(h_flat)
    hits = []
    n_experts = len(moe.experts)
    for e in range(n_experts):
        sel_t, sel_k = (idx_flat == e).nonzero(as_tuple=True)
        n_hit = int(sel_t.numel())
        hits.append(n_hit)
        if n_hit == 0:
            continue
        k1, k2 = expert_keys(moe.li, e)
        h_sel = h_flat[sel_t]
        out = _OffloadedExpertCall.apply(
            h_sel, offload, k1, k2, lr, grad_clip, use_amp, masters, updated_set
        )
        y_flat = y_flat.index_add(0, sel_t, out.to(y_flat.dtype) * g_flat[sel_t, sel_k].unsqueeze(-1))
    if xray is not None:
        xray["expert_hits"] = hits
        xray["memorize_hits"] = sum(hits[: moe._n_mem])
        xray["generalize_hits"] = sum(hits[moe._n_mem:])
    return y_flat.view(B, T, d), xray


def _offloaded_block_forward(blk, h, offload, lr, grad_clip, use_amp, masters, updated_set, want_xray):
    if use_amp and h.is_cuda:
        with torch.amp.autocast("cuda", dtype=torch.float16):
            a, axr = blk.attn(blk.n1(h), 0, BASE, want_xray)
        h = h + a.float()
    else:
        a, axr = blk.attn(blk.n1(h), 0, BASE, want_xray)
        h = h + a
    f, mxr = _offloaded_moe_forward(
        blk.moe, blk.n2(h), offload, lr, grad_clip, use_amp, masters, updated_set, want_xray
    )
    h = h + f
    xray = {"attn": axr, "router": mxr} if want_xray else None
    return h, xray


def forward_offloaded(model, idx, offload, lr=0.0, grad_clip=1.0, use_amp=False,
                      masters=None, ckpt_blocks=False, want_xray=False):
    """Full causal LM forward using per-expert Offload.gather and optional block checkpointing."""
    h = model.emb(idx)
    updated_set = set()
    xrs = []
    use_ckpt = ckpt_blocks and torch.is_grad_enabled() and h.requires_grad and (not want_xray)
    for blk in model.blocks:
        if use_ckpt:
            def _fn(h_in, _blk=blk):
                y, _ = _offloaded_block_forward(
                    _blk, h_in, offload, lr, grad_clip, use_amp, masters, updated_set, False
                )
                return y
            h = grad_checkpoint(_fn, h, use_reentrant=False)
        else:
            h, xr = _offloaded_block_forward(
                blk, h, offload, lr, grad_clip, use_amp, masters, updated_set, want_xray
            )
            if want_xray:
                xrs.append(xr)
    if use_amp and h.is_cuda:
        with torch.amp.autocast("cuda", dtype=torch.float16):
            logits = model.head(model.norm(h))
        logits = logits.float()
    else:
        logits = model.head(model.norm(h))
    xray = {"layers": xrs} if want_xray else None
    return logits, xray, len(updated_set) // 2


# ------------------------------------------------------------ X-Ray (read-only)
def summarize_xray(cfg, xray, step, val_ce=None, tok_seen=0, elapsed_s=0.0, vram_gib=0.0):
    """Summarize GlassMoE's read-only xray dict into compact JSON-serializable metrics."""
    kinds = ["memorize" if i < cfg.n_mem else "generalize" for i in range(cfg.n_experts)]
    rec = {
        "step": int(step),
        "val": None if val_ce is None else round(float(val_ce), 5),
        "tok_seen": int(tok_seen),
        "elapsed_s": round(float(elapsed_s), 2),
        "vram_gib": round(float(vram_gib), 3),
        "n_experts": int(cfg.n_experts),
        "n_mem": int(cfg.n_mem),
        "top_k": int(cfg.top_k),
        "expert_kinds": kinds,
        "layers": {},
    }
    for li, lx in enumerate(xray["layers"]):
        r = lx["router"]
        hits = [int(h) for h in r["expert_hits"]]
        mem_h = int(r["memorize_hits"])
        gen_h = int(r["generalize_hits"])
        tot_h = max(1, mem_h + gen_h)
        gates = r["gates"].float()
        r_logits = r["router_logits"].float()
        probs = torch.softmax(r_logits, dim=-1)
        ent = float(-(probs * probs.clamp_min(1e-12).log()).sum(dim=-1).mean().item())
        hits_arr = np.asarray(hits, dtype=np.float64)
        cv = float(hits_arr.std() / hits_arr.mean()) if hits_arr.mean() > 0 else 0.0
        layer_info = {
            "expert_hits": hits,
            "memorize_hits": mem_h,
            "generalize_hits": gen_h,
            "mem_frac": round(mem_h / float(tot_h), 4),
            "active_experts": int((hits_arr > 0).sum()),
            "load_balance_cv": round(cv, 4),
            "router_entropy": round(ent, 4),
            "gate_mean": round(float(gates.mean().item()), 5),
            "gate_std": round(float(gates.std().item()), 5),
            "gate_min": round(float(gates.min().item()), 5),
            "gate_max": round(float(gates.max().item()), 5),
            "gate_top1_mean": round(float(gates[..., 0].mean().item()), 5),
        }
        if gates.shape[-1] >= 2:
            layer_info["gate_top2_mean"] = round(float(gates[..., 1].mean().item()), 5)
        rec["layers"]["L%d" % li] = layer_info
    return rec


# ------------------------------------------------------------ data
def load_pool_texts(pool_path):
    texts = []
    with open(pool_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            texts.append(json.loads(line)["text"])
    assert len(texts) > VAL_TAIL_ROWS, "pool too small (%d rows) for held-out val slice" % len(texts)
    return texts[:-VAL_TAIL_ROWS], texts[-VAL_TAIL_ROWS:]


class PackedStream:
    """On-the-fly uniform row tokenizer packed into (batch, seq) LM windows.

    When `seed` is provided and `next_batch(..., step=S)` is called, the batch
    for step S is a pure function of (seed, S) — matching train_pool.py — so
    resuming at any step always lands on the exact rows an uninterrupted run
    would have used without depending on buffer or RNG history.
    """

    def __init__(self, texts, tok, vocab_size, rng, wrap_vocab=False, seed=None):
        self.texts = texts
        self.tok = tok
        self.vocab_size = int(vocab_size)
        self.rng = rng
        self.wrap_vocab = wrap_vocab
        self.seed = None if seed is None else int(seed)
        self.buf = []

    def _encode_text(self, text):
        ids = self.tok.encode(text, add_bos=False)
        if not ids:
            return []
        if ids[-1] != EOS_ID:
            ids.append(EOS_ID)
        if self.wrap_vocab:
            ids = [i % self.vocab_size for i in ids]
        return ids

    def next_batch(self, batch, seq, device, step=None):
        need = batch * (seq + 1)
        if step is not None and self.seed is not None:
            sr = np.random.default_rng([self.seed, int(step)])
            buf = []
            while len(buf) < need:
                row_idx = int(sr.integers(0, len(self.texts)))
                buf.extend(self._encode_text(self.texts[row_idx]))
            start = int(sr.integers(0, len(buf) - need + 1)) if len(buf) > need else 0
            chunk = buf[start:start + need]
        else:
            while len(self.buf) < need:
                row_idx = int(self.rng.integers(0, len(self.texts)))
                self.buf.extend(self._encode_text(self.texts[row_idx]))
            chunk = self.buf[:need]
            self.buf = self.buf[need:]
        t = torch.tensor(chunk, dtype=torch.long).view(batch, seq + 1)
        x = t[:, :-1].contiguous().to(device)
        y = t[:, 1:].contiguous().to(device)
        return x, y


def eval_val(model, offload, val_seqs, seq, device, use_amp=False, want_xray_first=False, resident=False):
    tot_loss = 0.0
    n_eval = 0
    xray_out = None
    model.eval()
    with torch.no_grad():
        for i, ids in enumerate(val_seqs):
            if len(ids) < 2:
                continue
            w = ids[: seq + 1]
            t = torch.tensor(w, dtype=torch.long, device=device).unsqueeze(0)
            x, y = t[:, :-1], t[:, 1:]
            want_xr = want_xray_first and (xray_out is None)
            if resident:
                logits, xr, _ = forward_resident(
                    model, x, use_amp=use_amp, ckpt_blocks=False, want_xray=want_xr
                )
            else:
                logits, xr, _ = forward_offloaded(
                    model, x, offload, lr=0.0, use_amp=use_amp, ckpt_blocks=False, want_xray=want_xr
                )
            loss = lm_loss(logits, y)
            if torch.isfinite(loss):
                tot_loss += float(loss.item())
                n_eval += 1
            if want_xr:
                xray_out = xr
    model.train()
    return (tot_loss / max(1, n_eval)), xray_out


# ------------------------------------------------------------ checkpoints
def _shared_state_dict(model):
    sd = {}
    for k, v in model.state_dict().items():
        if not v.is_meta:
            sd[k] = v.detach().to("cpu", dtype=torch.float32)
    return sd


def _load_shared_state_dict(model, sd, device):
    with torch.no_grad():
        params = dict(model.named_parameters())
        for k, v in sd.items():
            if k in params and not params[k].is_meta:
                params[k].copy_(v.to(device=device, dtype=torch.float32))
    model.head.weight = model.emb.weight


def save_offload_ckpt(path, model, offload, masters, cfg, opt_shared, opt_name,
                      step, best_val, tok_seen, n_params, rng, stream_buf):
    ck = {
        "format": "moe_v3_offload_v1",
        "cfg": {k: getattr(cfg, k) for k in (
            "vocab", "d", "n_layers", "n_heads", "n_experts", "n_mem",
            "top_k", "mem_ffn", "gen_ffn", "seq",
        )},
        "n_params": int(n_params),
        "shared_state": _shared_state_dict(model),
        "expert_host": {k: v.detach().to("cpu", dtype=torch.float16) for k, v in offload.host.items()},
        "opt_name": opt_name,
        "opt": opt_shared.state_dict() if opt_name != "sgd" else None,
        "rng": {
            "torch": torch.get_rng_state().cpu().to(torch.uint8),
            "cuda": ([s.cpu().to(torch.uint8) for s in torch.cuda.get_rng_state_all()]
                     if torch.cuda.is_available() else []),
            "numpy": rng.bit_generator.state,
        },
        "stream_buf": list(stream_buf),
        "step": int(step),
        "best_val": float(best_val),
        "tok_seen": int(tok_seen),
    }
    if masters is not None:
        ck["expert_master_fp32"] = {k: v.detach().to("cpu", dtype=torch.float32) for k, v in masters.items()}
    atomic_torch_save(ck, path)


def load_offload_ckpt(path, model, offload, masters, opt_shared, opt_name, rng, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    _load_shared_state_dict(model, ck["shared_state"], device)
    for k, v in ck["expert_host"].items():
        assert v.dtype == torch.float16, "unexpected expert dtype in ckpt: %s" % v.dtype
        offload.host[k].copy_(v, non_blocking=False)
    if masters is not None and "expert_master_fp32" in ck:
        for k, v in ck["expert_master_fp32"].items():
            masters[k].copy_(v.to("cpu", dtype=torch.float32))
    elif masters is not None:
        for k, v in offload.host.items():
            masters[k].copy_(v.to("cpu", dtype=torch.float32))
    if opt_name != "sgd" and ck.get("opt") is not None:
        opt_shared.load_state_dict(ck["opt"])
    rs = ck.get("rng")
    if rs:
        torch.set_rng_state(rs["torch"].cpu().to(torch.uint8))
        if torch.cuda.is_available() and rs.get("cuda"):
            torch.cuda.set_rng_state_all([s.cpu().to(torch.uint8) for s in rs["cuda"]])
        rng.bit_generator.state = rs["numpy"]
    return (
        int(ck["step"]) + 1,
        float(ck.get("best_val", float("inf"))),
        int(ck.get("tok_seen", 0)),
        list(ck.get("stream_buf", [])),
    )


def _restore_rng_state(rs, rng):
    if not rs:
        return
    if rs.get("torch") is not None:
        torch.set_rng_state(rs["torch"].detach().cpu().to(torch.uint8))
    if torch.cuda.is_available() and rs.get("cuda"):
        torch.cuda.set_rng_state_all([s.detach().cpu().to(torch.uint8) for s in rs["cuda"]])
    if rs.get("numpy") is not None:
        rng.bit_generator.state = rs["numpy"]


def _resident_state_dict(model):
    """Snapshot resident model weights as CPU fp16 tensors (preserving tied head)."""
    sd = {}
    emb_cpu = None
    head_is_emb = model.head.weight is model.emb.weight
    for k, v in model.state_dict().items():
        if v.is_meta:
            continue
        assert v.dtype != torch.bfloat16, "law violation: bfloat16 tensor %s" % k
        if k == "emb.weight":
            emb_cpu = v.detach().to("cpu", dtype=torch.float16)
            sd[k] = emb_cpu
        elif k == "head.weight" and head_is_emb and emb_cpu is not None:
            sd[k] = emb_cpu
        else:
            sd[k] = v.detach().to("cpu", dtype=torch.float16)
    return sd


def _load_resident_state_dict(model, sd, device):
    with torch.no_grad():
        params = dict(model.named_parameters())
        expected = {k for k, p in params.items() if not p.is_meta}
        loaded = set()
        for k, v in sd.items():
            assert v.dtype != torch.bfloat16, "law violation: bfloat16 tensor %s in ckpt" % k
            if k in params and not params[k].is_meta:
                params[k].copy_(v.to(device=device, dtype=params[k].dtype), non_blocking=False)
                loaded.add(k)
        missing = expected - loaded
        assert not missing, "missing parameters in resident checkpoint: %s" % sorted(missing)[:8]
    model.head.weight = model.emb.weight


def save_resident_ckpt(path, model, cfg, opt_shared, opt_name,
                       step, best_val, tok_seen, n_params, rng, seed):
    lr_val = float(opt_shared.param_groups[0]["lr"])
    opt_state = {"lr": lr_val} if opt_name == "sgd" else opt_shared.state_dict()
    ck = {
        "format": "moe_v3_resident_v1",
        "cfg": {k: getattr(cfg, k) for k in (
            "vocab", "d", "n_layers", "n_heads", "n_experts", "n_mem",
            "top_k", "mem_ffn", "gen_ffn", "seq",
        )},
        "n_params": int(n_params),
        "state_dict": _resident_state_dict(model),
        "opt_name": opt_name,
        "opt": opt_state,
        "rng": {
            "torch": torch.get_rng_state().cpu().to(torch.uint8),
            "cuda": ([s.cpu().to(torch.uint8) for s in torch.cuda.get_rng_state_all()]
                     if torch.cuda.is_available() else []),
            "numpy": rng.bit_generator.state,
        },
        "seed": int(seed),
        "step": int(step),
        "best_val": float(best_val),
        "tok_seen": int(tok_seen),
    }
    atomic_torch_save(ck, path)
    del ck


def load_resident_ckpt(path, model, opt_shared, opt_name, rng, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    _load_resident_state_dict(model, ck["state_dict"], device)
    ck_opt = ck.get("opt")
    ck_lr = None
    if opt_name == "sgd":
        if isinstance(ck_opt, dict) and "lr" in ck_opt:
            ck_lr = float(ck_opt["lr"])
    elif ck_opt is not None:
        opt_shared.load_state_dict(ck_opt)
    _restore_rng_state(ck.get("rng"), rng)
    out = (
        int(ck["step"]) + 1,
        float(ck.get("best_val", float("inf"))),
        int(ck.get("tok_seen", 0)),
        ck.get("seed"),
        ck_lr,
    )
    del ck
    return out


def format_duration(seconds):
    if not math.isfinite(seconds) or seconds < 0:
        return "n/a"
    if seconds < 3600:
        return "%.1f min" % (seconds / 60.0)
    if seconds < 86400:
        return "%.2f hr" % (seconds / 3600.0)
    return "%.2f days" % (seconds / 86400.0)


# ------------------------------------------------------------ main
def parse_args():
    ap = argparse.ArgumentParser(description="Train GlassNet MoE v3 from scratch with Offload.")
    ap.add_argument("--preset", default="b15", help="Cfg preset (smoke|small|b08|b15)")
    ap.add_argument("--steps", type=int, default=1000, help="Total training steps")
    ap.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    ap.add_argument("--seq", type=int, default=None, help="Sequence length (default: cfg.seq)")
    ap.add_argument("--batch", type=int, default=1, help="Batch size (windows per step)")
    ap.add_argument("--out", default=DEFAULT_OUT, help="Checkpoint/X-Ray output directory")
    ap.add_argument("--pool", default=DEFAULT_POOL, help="Path to pool.jsonl")
    ap.add_argument("--tokenizer", default=DEFAULT_TOKENIZER, help="Path to tokenizer.json")
    ap.add_argument("--log", default=DEFAULT_LOG, help="Training log path")
    ap.add_argument("--seed", type=int, default=31, help="RNG seed")
    ap.add_argument("--log-every", type=int, default=LOG_EVERY, help="Log interval in steps")
    ap.add_argument("--val-every", type=int, default=VAL_EVERY, help="Validation + X-Ray interval in steps")
    ap.add_argument("--ck-every", type=int, default=CK_EVERY, help="Checkpoint interval in steps")
    ap.add_argument("--opt", choices=("sgd", "adamw-shared", "adamw"), default="sgd",
                    help="Optimizer: sgd (no momentum, default), adamw-shared (shared params only), or adamw (all params in --resident)")
    ap.add_argument("--grad-clip", type=float, default=1.0, help="Grad norm clip (0 disables)")
    ap.add_argument("--amp", action="store_true",
                    help="Use torch.amp.autocast('cuda', dtype=torch.float16) (NO bfloat16)")
    ap.add_argument("--ckpt-blocks", action="store_true",
                    help="Enable gradient checkpointing per MoEBlock (lower VRAM, extra H2D gather)")
    ap.add_argument("--no-ckpt", action="store_true",
                    help="Resident mode only: disable the forced per-block gradient checkpointing "
                         "(faster, needs more VRAM; 2026-12-31 throughput sweep)")
    ap.add_argument("--master-fp32", action="store_true",
                    help="Keep fp32 CPU master copy of experts alongside pinned fp16 offload")
    ap.add_argument("--resident", action="store_true",
                    help="Keep all model params on device in fp16 (no Offload.gather, ckpt_blocks forced on)")
    ap.add_argument("--shared-fp32", action="store_true",
                    help="In --resident mode, keep only small shared params in fp32 (experts stay fp16)")
    ap.add_argument("--dry-run", action="store_true",
                    help="CPU dry-run: smoke preset, 3 steps, no save")
    ap.add_argument("--gpu-smoke", action="store_true",
                    help="CUDA smoke: 10 real steps with chosen preset, prints VRAM + tok/s, no save")
    return ap.parse_args()


def _report_oom(log_path, phase, exc, progress=None):
    alloc = vram_alloc_gib()
    peak = vram_peak_gib()
    reserved = (torch.cuda.memory_reserved() / float(2 ** 30)) if torch.cuda.is_available() else 0.0
    free_b, total_b = (torch.cuda.mem_get_info() if torch.cuda.is_available() else (0, 0))
    append_log(log_path, "=== OOM ===")
    append_log(log_path, "phase=%s | error=%s" % (phase, str(exc).splitlines()[0]))
    if progress is not None:
        p_alloc = progress["params_allocated"]
        p_tot = progress["exact_n_params"]
        append_log(
            log_path,
            "build_progress: subphase=%s | layers_done=%d/%d | experts_done=%d/%d | params_allocated=%d/%d (%.1f%%, %.2fM)"
            % (
                progress["phase"],
                progress["layers_done"],
                progress["n_layers"],
                progress["experts_done"],
                progress["n_layers"] * progress["n_experts_per_layer"],
                p_alloc,
                p_tot,
                100.0 * p_alloc / max(1, p_tot),
                p_alloc / 1e6,
            ),
        )
    append_log(
        log_path,
        "vram: alloc=%.3f GiB | reserved=%.3f GiB | peak=%.3f GiB | cuda_free=%.3f / %.3f GiB"
        % (alloc, reserved, peak, free_b / float(2 ** 30), total_b / float(2 ** 30)),
    )


def main():
    args = parse_args()

    if args.dry_run:
        preset = "smoke"
        steps = 3
        device = "cpu"
        save_enabled = False
        log_path = None
        use_amp = False
    elif args.gpu_smoke:
        assert torch.cuda.is_available(), "--gpu-smoke requires CUDA"
        preset = args.preset
        steps = 10
        device = "cuda"
        save_enabled = False
        log_path = None
        use_amp = args.amp
    else:
        preset = args.preset
        steps = args.steps
        device = "cuda" if torch.cuda.is_available() else "cpu"
        save_enabled = True
        log_path = args.log
        use_amp = args.amp and (device == "cuda")

    cfg = Cfg(preset)
    seq = cfg.seq if args.seq is None else int(args.seq)
    assert seq >= 2, "seq must be >= 2"
    assert args.batch >= 1, "batch must be >= 1"
    assert args.log_every >= 1, "log_every must be >= 1"
    assert args.val_every >= 1, "val_every must be >= 1"
    assert args.ck_every >= 1, "ck_every must be >= 1"
    cap_gib = resolve_vram_cap_gib()
    counts = cfg.counts()
    ckpt_blocks = (args.ckpt_blocks or (args.resident and not args.no_ckpt))
    if not args.resident and args.opt == "adamw":
        raise ValueError("--opt adamw requires --resident (use --opt adamw-shared for offloaded mode)")

    append_log(
        log_path,
        "[moe-v3] preset=%s | device=%s | seq=%d | batch=%d | steps=%d | lr=%g | opt=%s | amp=%s | ckpt_blocks=%s | master_fp32=%s | resident=%s | shared_fp32=%s | vram_cap=%.2f GiB | dry_run=%s | gpu_smoke=%s"
        % (preset, device, seq, args.batch, steps, args.lr, args.opt, use_amp,
           ckpt_blocks, args.master_fp32, args.resident, args.shared_fp32, cap_gib, args.dry_run, args.gpu_smoke),
    )

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    t_build = time.time()
    try:
        if args.resident:
            offload = None
            masters = None
            model, shared_params, all_params, n_params, n_shared, n_experts = build_resident_model(
                cfg, device=device, seed=args.seed, shared_fp32=args.shared_fp32
            )
            expert_host_gib = 0.0
            param_gib = sum(p.numel() * p.element_size() for p in all_params) / float(2 ** 30)
            opt_params = all_params
            append_log(
                log_path,
                "[moe-v3] built (resident) in %.1fs | n_params=%d (%.2fM) | shared=%.2fM (%s) | experts=%.2fM (fp16) | param_mem=%.3f GiB | cfg.counts=%s"
                % (time.time() - t_build, n_params, n_params / 1e6, n_shared / 1e6,
                   "fp32" if args.shared_fp32 else "fp16", n_experts / 1e6, param_gib, counts),
            )
        else:
            model, offload, masters, shared_params, n_params, n_shared, n_experts = build_offloaded_model(
                cfg, device=device, cap_gib=cap_gib, seed=args.seed, master_fp32=args.master_fp32
            )
            all_params = shared_params
            opt_params = shared_params
            expert_host_gib = sum(t.numel() * t.element_size() for t in offload.host.values()) / float(2 ** 30)
            append_log(
                log_path,
                "[moe-v3] built in %.1fs | n_params=%d (%.2fM) | shared=%.2fM | experts=%.2fM | offload_host=%.2f GiB (%s) | cfg.counts=%s"
                % (time.time() - t_build, n_params, n_params / 1e6, n_shared / 1e6, n_experts / 1e6,
                   expert_host_gib,
                   "pinned fp16" if torch.cuda.is_available() else "cpu fp16",
                   counts),
            )
    except torch.cuda.OutOfMemoryError as exc:
        _report_oom(log_path, "build", exc, getattr(exc, "_glassnet_build_progress", None))
        sys.exit(2)

    if device == "cuda":
        alloc_after_build = assert_vram_under_cap(cap_gib, "after-build")
        append_log(log_path, "[moe-v3] post-build GPU VRAM allocated: %.3f GiB" % alloc_after_build)

    # Optimizer: SGD with NO momentum (documented 6 GB recipe), adamw-shared, or adamw (resident)
    if args.opt == "sgd":
        opt_shared = torch.optim.SGD(opt_params, lr=args.lr)
    elif args.opt == "adamw-shared":
        opt_shared = torch.optim.AdamW(shared_params, lr=args.lr, weight_decay=0.01)
    else:
        opt_shared = torch.optim.AdamW(all_params, lr=args.lr, weight_decay=0.01)

    # Data
    tok = BPETokenizer.load(args.tokenizer)
    wrap_vocab = cfg.vocab < len(tok.vocab)
    if wrap_vocab:
        append_log(
            log_path,
            "[moe-v3] note: cfg.vocab (%d) < tokenizer vocab (%d); wrapping token ids modulo %d for smoke/dry-run"
            % (cfg.vocab, len(tok.vocab), cfg.vocab),
        )
    train_texts, val_texts = load_pool_texts(args.pool)
    rng = np.random.default_rng(args.seed)
    stream = PackedStream(train_texts, tok, cfg.vocab, rng, wrap_vocab=wrap_vocab, seed=args.seed)
    val_seqs = []
    for txt in val_texts:
        ids = tok.encode(txt, add_bos=False)
        if wrap_vocab:
            ids = [i % cfg.vocab for i in ids]
        val_seqs.append(ids)
    append_log(
        log_path,
        "[moe-v3] data=%s | train_rows=%d | val_rows=%d | tok_vocab=%d | seed=%d"
        % (args.pool, len(train_texts), len(val_texts), len(tok.vocab), args.seed),
    )

    # Resume from latest.pt when present
    start_step = 0
    best_val = float("inf")
    tok_seen = 0
    if save_enabled:
        os.makedirs(args.out, exist_ok=True)
        latest_path = os.path.join(args.out, "latest.pt")
        if os.path.exists(latest_path):
            if args.resident:
                start_step, best_val, tok_seen, ck_seed, ck_lr = load_resident_ckpt(
                    latest_path, model, opt_shared, args.opt, rng, device
                )
                if ck_seed is not None and int(ck_seed) != int(args.seed):
                    append_log(
                        log_path,
                        "[moe-v3] WARNING: ckpt seed=%s != cli seed=%d (data stream uses cli seed)"
                        % (ck_seed, args.seed),
                    )
                if ck_lr is not None and ck_lr != float(args.lr):
                    append_log(
                        log_path,
                        "[moe-v3] note: ckpt recorded lr=%g, continuing with cli lr=%g"
                        % (ck_lr, args.lr),
                    )
            else:
                start_step, best_val, tok_seen, buf = load_offload_ckpt(
                    latest_path, model, offload, masters, opt_shared, args.opt, rng, device
                )
                stream.buf = buf
            append_log(
                log_path,
                "RESUMED from step %d | best %.4f | tok_seen=%d" % (start_step, best_val, tok_seen),
            )

    def _save_ckpt(path, step_idx):
        if args.resident:
            save_resident_ckpt(
                path, model, cfg, opt_shared, args.opt,
                step_idx, best_val, tok_seen, n_params, rng, args.seed,
            )
        else:
            save_offload_ckpt(
                path, model, offload, masters, cfg, opt_shared, args.opt,
                step_idx, best_val, tok_seen, n_params, rng, stream.buf,
            )

    # Graceful stop on SIGTERM/SIGINT: finish current step, atomically save latest.pt, exit.
    stop_state = {"sig": None}
    prev_handlers = {}
    if save_enabled:
        def _handle_stop(signum, _frame):
            if stop_state["sig"] is None:
                stop_state["sig"] = signum
        for _sig in (signal.SIGTERM, signal.SIGINT):
            prev_handlers[_sig] = signal.getsignal(_sig)
            signal.signal(_sig, _handle_stop)

    xray_path = os.path.join(args.out, "xray.jsonl") if save_enabled else None
    t_start = time.time()
    train_time_s = 0.0
    step_tok_acc = 0
    t_window = t_start
    last_loss = float("nan")
    final_val = None
    last_xray_rec = None
    interrupted = False
    steps_done = 0

    model.train()
    phase = "init"
    try:
        for step in range(start_step, steps):
            t_step0 = time.time()
            x, y = stream.next_batch(args.batch, seq, device, step=step)
            opt_shared.zero_grad(set_to_none=True)

            phase = "step-%d-forward" % step
            if args.resident:
                logits, _, _ = forward_resident(
                    model, x, use_amp=use_amp, ckpt_blocks=ckpt_blocks, want_xray=False
                )
            else:
                logits, _, _ = forward_offloaded(
                    model, x, offload,
                    lr=args.lr, grad_clip=args.grad_clip,
                    use_amp=use_amp, masters=masters,
                    ckpt_blocks=ckpt_blocks, want_xray=False,
                )
            loss = lm_loss(logits, y)
            loss_val = float(loss.item())
            if not math.isfinite(loss_val):
                append_log(log_path, "[moe-v3] WARNING step %d non-finite loss %.6s -> skipping backward" % (step, loss_val))
                opt_shared.zero_grad(set_to_none=True)
                del logits, loss
                continue

            phase = "step-%d-backward" % step
            loss.backward()
            if args.grad_clip and args.grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(opt_params, args.grad_clip)
            phase = "step-%d-opt_step" % step
            opt_shared.step()
            del logits, loss
            train_time_s += (time.time() - t_step0)

            last_loss = loss_val
            n_tok = int(x.numel())
            tok_seen += n_tok
            step_tok_acc += n_tok
            steps_done += 1
            cur_vram = assert_vram_under_cap(cap_gib, "step-%d" % step)

            elapsed = time.time() - t_start
            if (
                args.dry_run
                or args.gpu_smoke
                or (step == start_step)
                or (step % args.log_every == 0)
                or (step == steps - 1)
                or (stop_state["sig"] is not None)
            ):
                dt_win = max(1e-6, time.time() - t_window)
                tok_s = step_tok_acc / dt_win
                append_log(
                    log_path,
                    "step %6d | ce %.4f | tok/s %8.1f | vram %.3f GiB (peak %.3f) | elapsed %.1fs"
                    % (step, loss_val, tok_s, cur_vram, vram_peak_gib(), elapsed),
                )
                step_tok_acc = 0
                t_window = time.time()

            do_val = (
                save_enabled and (((step + 1) % args.val_every == 0) or (step == steps - 1))
            ) or ((args.dry_run or args.gpu_smoke) and (step == steps - 1))
            if do_val:
                phase = "step-%d-val" % step
                val_ce, xr = eval_val(
                    model, offload, val_seqs, seq, device,
                    use_amp=use_amp, want_xray_first=True, resident=args.resident,
                )
                final_val = val_ce
                append_log(
                    log_path,
                    "[moe-v3] VAL step %d | val_ce %.4f | best %.4f | vram %.3f GiB"
                    % (step, val_ce, min(best_val, val_ce), vram_alloc_gib()),
                )
                if xr is not None:
                    xr_rec = summarize_xray(
                        cfg, xr, step=step, val_ce=val_ce, tok_seen=tok_seen,
                        elapsed_s=time.time() - t_start, vram_gib=vram_peak_gib(),
                    )
                    last_xray_rec = xr_rec
                    if xray_path is not None:
                        append_jsonl(xray_path, xr_rec)
                    l0 = xr_rec["layers"]["L0"]
                    append_log(
                        log_path,
                        "[moe-v3] XRAY L0 | mem_hits=%d gen_hits=%d mem_frac=%.3f active=%d/%d entropy=%.3f gate_mean=%.3f"
                        % (l0["memorize_hits"], l0["generalize_hits"], l0["mem_frac"],
                           l0["active_experts"], cfg.n_experts, l0["router_entropy"], l0["gate_mean"]),
                    )
                if val_ce < best_val:
                    best_val = val_ce
                    if save_enabled:
                        _save_ckpt(os.path.join(args.out, "best.pt"), step)

            if save_enabled and (((step + 1) % args.ck_every == 0) or (stop_state["sig"] is not None)):
                _save_ckpt(os.path.join(args.out, "latest.pt"), step)

            if stop_state["sig"] is not None:
                interrupted = True
                append_log(
                    log_path,
                    "[moe-v3] signal %d received -> saved latest.pt at step %d, exiting"
                    % (stop_state["sig"], step),
                )
                break
    except torch.cuda.OutOfMemoryError as exc:
        _report_oom(log_path, phase, exc)
        sys.exit(2)
    finally:
        for _sig, _h in prev_handlers.items():
            signal.signal(_sig, _h)

    if save_enabled and (not interrupted) and steps > start_step:
        _save_ckpt(os.path.join(args.out, "latest.pt"), steps - 1)
        _save_ckpt(os.path.join(args.out, "final.pt"), steps - 1)

    total_elapsed = max(1e-6, time.time() - t_start)
    pure_train_s = max(1e-6, train_time_s)
    run_steps = steps_done
    run_tok = run_steps * args.batch * seq
    avg_tok_s = run_tok / pure_train_s if run_steps > 0 else 0.0
    peak_gib = vram_peak_gib()
    if device == "cuda":
        assert peak_gib <= HARD_VRAM_LIMIT_GIB, (
            "Final peak VRAM %.3f GiB exceeded hard limit %.2f GiB" % (peak_gib, HARD_VRAM_LIMIT_GIB)
        )
    t_100m = (100e6 / avg_tok_s) if avg_tok_s > 0 else float("inf")
    t_1b = (1e9 / avg_tok_s) if avg_tok_s > 0 else float("inf")

    append_log(log_path, "=== SUMMARY ===")
    append_log(log_path, "preset=%s | n_params=%d (%.2fM, counts.active=%.1fM)"
               % (preset, n_params, n_params / 1e6, counts["active_m"]))
    append_log(log_path, "offload_host=%.2f GiB | peak_vram=%.3f GiB (cap %.2f GiB)"
               % (expert_host_gib, peak_gib, cap_gib))
    append_log(log_path, "steps_run=%d | tokens_run=%d | train_time=%.2fs | wall_elapsed=%.2fs | tok/s=%.1f"
               % (run_steps, run_tok, pure_train_s, total_elapsed, avg_tok_s))
    append_log(log_path, "projected: 100M tokens = %s | 1B tokens = %s"
               % (format_duration(t_100m), format_duration(t_1b)))
    if final_val is not None:
        append_log(log_path, "last_loss=%.4f | last_val_ce=%.4f | best_val=%.4f"
                   % (last_loss, final_val, best_val))
    if last_xray_rec is not None and (args.dry_run or args.gpu_smoke):
        append_log(log_path, "sample_xray_json=" + json.dumps(last_xray_rec))
    if interrupted:
        sys.exit(128 + int(stop_state["sig"]))


if __name__ == "__main__":
    main()
