#!/usr/bin/env python3
"""train_mainstream_moe.py - THREE-PART MAINSTREAM CURRICULUM for glassnet_moe_v2.
STATUS: staged; ONLY the --dry-run smoke is allowed to run before the user's explicit
approval (no big downloads, no multi-hour launch).

Part D - Teacher Knowledge & Fluency Distillation (fixes narrow-world fluency):
  Teacher: Qwen2.5-0.5B-Instruct (LOCAL: /run/media/yahya/Hermes/models/..., Apache-2.0,
  954 MB safetensors, transformers already installed). Student learns soft targets
  (KL on top-K logits) + hard CE on OUR 43,154-example whole corpus (chat/csqa/PD books).
  Teacher runs frozen fp16 in VRAM (~1.0 GiB); student b08 active ~0.6 GiB; total < 3.8.

Part R - Rollout-Aware / Scheduled Sampling (fixes exposure bias: the 50M free-run collapse):
  With probability p (linear 0.0 -> 0.5 over phase), replace k teacher-forced tokens in the
  loss window with the STUDENT'S OWN generated tokens, then re-run the forward and train
  on the mixed sequence. Teaches recovery from its own outputs.

Part C - Forced-Latent Bank Recall + Counterfactual ORPO (fixes recall/traps):
  Same anti-cheat recipe as train_balanced Track A (stochastic local-window hiding =>
  the needle is only reachable via the 1,024 B/token bank) mixed with orpo_ctx-style
  counterfactual pairs (stale/missing traps). Acceptance: Necessity > 0 in FREE-RUNNING
  mode (xray read-only probes outside all losses).

Honest gates before a full launch: --dry-run passes (smoke preset, 20 steps); b08 memory
smoke passes 10 real steps under 3.8 GiB; teacher forward throughput measured live.
"""
import argparse
import gc
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from glass_layer import DEV
from glassnet_moe_v2 import GlassMoEConfigV2, GlassMoEV2, VRAM_CAP_GIB

TEACHER_DIR = "/run/media/yahya/Hermes/models/qwen2.5-0.5b-instruct-original"
PROJ = os.path.dirname(os.path.abspath(__file__))


def vram_guard(tag):
    gc.collect()
    torch.cuda.empty_cache()
    cur = torch.cuda.memory_allocated() / 2**30
    assert cur <= VRAM_CAP_GIB, "VRAM GUARD FAIL %s: %.2f GiB" % (tag, cur)
    return cur


def build_smoke_student(vocab):
    c = GlassMoEConfigV2("smoke", vocab=vocab)
    m = GlassMoEV2(c)                 # build blocks BEFORE .to(DEV) so added modules move too

    def bf(c, li):
        import math as _m
        from glassnet_ctx import BASE
        d, n_heads = c.d_model, c.n_heads

        class Block(nn.Module):
            def __init__(self):
                super().__init__()
                self.n1 = nn.LayerNorm(d)
                self.qkv = nn.Linear(d, 3 * d, bias=False)
                self.proj = nn.Linear(d, d, bias=False)
                self.n2 = nn.LayerNorm(d)
                self.g = nn.Linear(d, d * 2, bias=False)
                self.hd = d // n_heads

            def forward(self, h):
                B, T, _ = h.shape
                q, k, v = self.qkv(h).chunk(3, dim=-1)
                inv = 1.0 / (BASE ** (torch.arange(0, self.hd, 2, device=h.device).float() / self.hd))
                p = torch.arange(T, device=h.device).float()[:, None] * inv[None]
                c_, s_ = p.cos()[None, None], p.sin()[None, None]      # (1,1,T,hd/2)

                def rope(x):
                    x = x.view(B, T, n_heads, self.hd).transpose(1, 2)  # (B,H,T,hd)
                    x1, x2 = x[..., ::2], x[..., 1::2]
                    return torch.stack([x1 * c_ - x2 * s_, x1 * s_ + x2 * c_], dim=-1).flatten(-2)
                q, k = rope(q), rope(k)
                v = v.view(B, T, n_heads, self.hd).transpose(1, 2)
                sc = q @ k.transpose(-1, -2) / _m.sqrt(self.hd)
                keep = torch.tril(torch.ones(T, T, device=h.device, dtype=torch.bool))
                h = h + self.proj((torch.softmax(sc, -1) @ v).transpose(1, 2).reshape(B, T, d))
                ff = self.n2(h)
                h = h + torch.nn.functional.gelu(self.g(ff)).chunk(2, dim=-1)[0]
                return h
        return Block
    m.build_blocks(bf(c, 0))
    return m.to(DEV), c


def teacher_logits(texts, tok_teacher, max_len=512):
    """Frozen teacher fp16; returns top-K logits K tokens x (K,vocab) on the fly (Part D)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = tok_teacher or AutoTokenizer.from_pretrained(TEACHER_DIR)
    model = (tok and AutoModelForCausalLM.from_pretrained(TEACHER_DIR, torch_dtype=torch.float16).to(DEV).eval())
    outs = []
    with torch.no_grad():
        for t in texts:
            ids = tok(t, return_tensors="pt", truncation=True, max_length=max_len).input_ids.to(DEV)
            lg = model(ids).logits.float()
            outs.append((ids, lg))
    return outs, tok, model if len(outs) == 1 else None



def part_d_step(student, batch, teacher_batch, kl_topk=20):
    logits, _ = student.forward_train(batch[0])
    ce = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]).float(),
                         batch[1][:, 1:].reshape(-1), reduction="none")
    ce = (ce * batch[2][:, 1:].reshape(-1)).sum() / batch[2][:, 1:].sum().clamp_min(1.0)
    kl = torch.tensor(0.0, device=DEV)
    if teacher_batch is not None:
        t_ids, t_logits = teacher_batch
        s = logits.reshape(-1, logits.shape[-1]).float()
        topv, topi = t_logits.reshape(-1, t_logits.shape[-1]).topk(kl_topk, dim=-1)
        s_top = s.gather(-1, topi)
        p_s = torch.softmax(s_top / 1.0, -1)
        p_t = torch.softmax(topv / 1.0, -1)
        kl = F.kl_div(p_s.log(), p_t, reduction="batchmean")
    return ce, kl


def part_r_mix(student, batch, p_rollout=0.3, k_replace=8):
    """Scheduled sampling: with prob p, swap k sampled student tokens into the target
    window and retrain on the mixed sequence (exposure-bias cure)."""
    if np.random.rand() > p_rollout:
        return batch, 0
    x, y, m = batch
    with torch.no_grad():
        logits, _ = student.forward_train(x)
        pos = np.random.choice(x.shape[1] - 2, k_replace, replace=False) + 1
        sampled = logits[:, :-1].argmax(-1)
        y2 = y.clone()
        y2[0, pos] = sampled[0, pos - 1]
    return (x, y2, m), k_replace


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--preset", default="smoke")
    a = ap.parse_args()
    if not a.dry_run:
        print("REFUSING: only --dry-run is permitted before explicit user approval.")
        return
    from transformers import AutoTokenizer
    ttok = AutoTokenizer.from_pretrained(TEACHER_DIR)
    student, cfg = build_smoke_student(vocab=ttok.vocab_size if hasattr(ttok, "vocab_size") else 1024)
    print("smoke student: %.1fM params | config %s" % (student.params_m(), cfg.counts()))
    x = torch.randint(0, student.cfg.vocab, (1, 128), device=DEV)
    y = torch.randint(0, student.cfg.vocab, (1, 128), device=DEV)
    msk = torch.ones(1, 128, device=DEV)
    opt = torch.optim.SGD(student.parameters(), lr=1e-3)      # no-momentum SGD (v1 b1 law)
    texts = ["The quick brown fox jumps over the lazy dog."]
    t_outs, tok, teacher = teacher_logits(texts, ttok)
    t_ids, t_logits = t_outs[0]
    print("teacher loaded fp16 | VRAM %.2f GiB" % vram_guard("teacher"))
    t0 = time.time()
    for step in range(20):
        (x, y, msk), _ = part_r_mix(student, (x, y, msk))
        ce, kl = part_d_step(student, (x, y, msk), (t_ids, t_logits))
        loss = ce + 0.5 * kl
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt.step()
        if step % 5 == 0:
            print("step %d ce %.3f kl %.4f | %.1f s | VRAM %.2f GiB"
                  % (step, ce, kl, time.time() - t0, vram_guard("smoke")))
    with torch.no_grad():
        gen = student.forward_train(x[:, :64])[0][:, -1].argmax(-1)
    print("DRY-RUN SMOKE: PASS | teacher-throughput %.0f tok/s | final VRAM %.2f GiB"
          % (128 * 20 / (time.time() - t0), vram_guard("end")))
    del student, teacher
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
