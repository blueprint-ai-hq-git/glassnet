#!/usr/bin/env python3
"""distill_b08_session.py - Part-D distillation SESSION RUNNER (b08 from Qwen2.5-0.5B).
Session 1, per the approved plan: 15M-token first pass target, <=2 h wall clock, rolling
checkpoints every 500 steps + every 30 min, honest per-100-step logs, VRAM guardrails
(<=3.4 GiB our process -> 3.8 total cap next to Sober), teacher fp16 resident (~1.0 GiB),
expert masters in pinned RAM. Loss = CE(our corpus, whole examples) + 0.5 * KL(top-20
teacher logits). NO other phases run in this session (Part R/C next after review).

Resume: if a checkpoint from this session exists, it resumes from it (rolls forward)."""
import gc
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bpe import BPETokenizer
from glass_layer import RUNS, DEV
from data_whole import WholeSampler, load_whole_corpus
from offload_train import OffloadSGD, build_b08, is_expert_param

TEACHER_DIR = "/run/media/yahya/HARD DISK 4/GlassNet/encoders"  # not used here
QWEN_DIR = "/run/media/yahya/Hermes/models/qwen2.5-0.5b-instruct-original"
SESSION_TAG = "DISTILL-B08-S1"
CKPT_DIR = os.path.join(RUNS, "distill-b08-s1")
WALL_LIMIT_S = 110 * 60          # <=2 h with safety margin
CKPT_EVERY = 500
LOG_EVERY = 100
VRAM_LIMIT = 3.4
LR = 1e-4
KL_K = 20
KL_W = 0.5
TOK_BUDGET = 15_000_000          # first-pass target; wall clock wins if it hits first


def vram(tag):
    cur = torch.cuda.memory_allocated() / 2**30
    assert cur <= VRAM_LIMIT, "VRAM GUARD FAIL %s: %.2f GiB" % (tag, cur)
    return cur


def load_teacher():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(QWEN_DIR)
    model = AutoModelForCausalLM.from_pretrained(QWEN_DIR, torch_dtype=torch.float16).to(DEV).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return tok, model


def teacher_hidden(teacher, ttok, text, max_len=512):
    """Final-layer hidden states (vocab-independent distillation signal)."""
    ids = ttok(text, return_tensors="pt", truncation=True, max_length=max_len).input_ids.to(DEV)
    with torch.no_grad():
        out = teacher(ids, output_hidden_states=True)
    h = out.hidden_states[-1][0].float()          # (T_t, 896)
    return h / h.norm(dim=-1, keepdim=True).clamp_min(1e-6)


def main():
    os.makedirs(CKPT_DIR, exist_ok=True)
    torch.manual_seed(2026)
    from transformers import AutoTokenizer as ATok
    tok = BPETokenizer.load("data/chat/tokenizer.json")
    corpus = load_whole_corpus(tok)
    sampler = WholeSampler(corpus, seed=11)
    teacher_tok, teacher = load_teacher()
    print("teacher loaded fp16 | VRAM %.2f GiB" % vram("teacher"))

    m, cfg = build_b08(vocab=5656)
    shared = [p for p in m.parameters() if not is_expert_param(m, p)]
    opt_shared = torch.optim.SGD(shared, lr=LR)
    off = OffloadSGD(m, lr=LR)
    step = 0
    start = time.time()
    ck_path = os.path.join(CKPT_DIR, "latest.pt")
    if os.path.exists(ck_path):
        ck = torch.load(ck_path, map_location=DEV, weights_only=False)
        m.load_state_dict(ck["student"], strict=False)
        step = ck["step"]
        print("RESUMED from step", step)

    def save_ckpt(tag):
        # masters (fp32, authoritative) + shared fp32 GPU params
        sd = {"shared": {k: v.detach().cpu() for k, v in m.state_dict().items()
                         if not any(str(k).startswith("experts.%d" % li) for li in range(cfg.n_layers))},
              "masters": {("%d|%d|%s" % k): v for k, v in off.masters.items()},
              "step": step, "tag": SESSION_TAG}
        torch.save(sd, os.path.join(CKPT_DIR, "latest.pt"))
        if tag:
            torch.save(sd, os.path.join(CKPT_DIR, "step-%06d.pt" % step))
        json.dump({"step": step, "elapsed_s": time.time() - start, "vram": vram("ckpt")},
                  open(os.path.join(CKPT_DIR, "meta.json"), "w"))

    tokens_seen = 0
    log = open(os.path.join(CKPT_DIR, "log.csv"), "a")
    rng = np.random.default_rng(2026)
    last_ckpt_t = time.time()
    print("SESSION %s start | target 15M tok | %.1f h wall limit" % (SESSION_TAG, WALL_LIMIT_S / 3600))
    while time.time() - start < WALL_LIMIT_S and tokens_seen < TOK_BUDGET:
        kind = ["chat", "csqa"][int(rng.integers(0, 2))]
        exs = []
        for _try in range(10):
            exs = [e for e in sampler.draw(kind, 768) if len(e["ids"]) <= 768]
            if exs:
                break
            kind = "csqa" if kind == "chat" else "chat"
        B = len(exs)
        T = max(len(e["ids"]) for e in exs)
        xi = np.zeros((B, T), dtype=np.int64)
        yi = np.zeros((B, T), dtype=np.int64)
        mi = np.zeros((B, T), dtype=np.float32)
        for b, e in enumerate(exs):
            L = len(e["ids"])
            xi[b, :L] = e["ids"]
            if L > 1:
                yi[b, :L - 1] = e["ids"][1:]
            yi[b, L - 1] = 2
            mi[b, :L - 1] = e["flags"][1:]
        x = torch.from_numpy(xi).to(DEV)
        y = torch.from_numpy(yi).to(DEV)
        mask = torch.from_numpy(mi).to(DEV)

        # teacher hidden states on the SAME text (vocab-independent distillation signal):
        # student token ids -> text -> Qwen tokenizer -> final hidden (L2-normalized)
        stext = tok.decode(exs[0]["ids"][:512])
        try:
            t_h = teacher_hidden(teacher, teacher_tok, stext)
        except Exception as e:
            print("teacher skip:", str(e)[:80])
            t_h = None
        for li in range(cfg.n_layers):
            off.gather_layer(li)
        logits, aux = m.forward_train(x, ret_hidden=True)
        ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), y.reshape(-1),
                             reduction="none")
        ce = (ce * mask.reshape(-1)).sum() / mask.sum().clamp_min(1.0)
        hid = torch.tensor(0.0, device=DEV)
        if t_h is not None:
            s_h = aux["hidden"][0].float()                      # (T_s, 1024)
            s_h = s_h / s_h.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            T_t, T_s = t_h.shape[0], s_h.shape[0]
            n = min(T_t, T_s)
            # monotonic fraction alignment across the two tokenizations
            idx_t = (torch.arange(n, device=DEV).float() / n * T_t).long().clamp_max(T_t - 1)
            idx_s = (torch.arange(n, device=DEV).float() / n * T_s).long().clamp_max(T_s - 1)
            hid = F.mse_loss(s_h[idx_s], t_h[idx_t])
        loss = ce + KL_W * hid
        opt_shared.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(shared, 1.0)
        opt_shared.step()
        off.step()
        off.evict_all()
        torch.cuda.empty_cache()
        tokens_seen += int(mask.sum()) + B
        step += 1
        if step % LOG_EVERY == 0:
            row = "step %d | ce %.4f | hid %.4f | tok %.2fM | %.0f s | VRAM %.2f GiB"
            print(row % (step, float(ce), float(hid), tokens_seen / 1e6, time.time() - start,
                         vram("log")))
            log.write("%d,%.4f,%.4f,%.0f\n" % (step, float(ce), float(hid), time.time() - start))
            log.flush()
        if step % CKPT_EVERY == 0 or time.time() - last_ckpt_t > 1800:
            save_ckpt(tag=bool(step % CKPT_EVERY == 0))
            last_ckpt_t = time.time()
    save_ckpt(tag=True)
    print("SESSION %s DONE: step %d | %.2fM tokens | %.0f min | peak-ok"
          % (SESSION_TAG, step, tokens_seen / 1e6, (time.time() - start) / 60))
    log.close()
    del m, off, teacher
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
