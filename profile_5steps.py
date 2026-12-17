#!/usr/bin/env python3
"""profile_5steps.py - 5 dry-run training steps with exact per-segment timing (no saves).
Segments: (i) teacher forward, (ii) student fwd+bwd, (iii) expert gather+evict,
(iv) OffloadSGD32 host update+refresh. Read-only w.r.t. checkpoints."""
import gc
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from glass_layer import DEV
from data_whole import WholeSampler, load_whole_corpus
from bpe import BPETokenizer
from offload_train import build_b08, is_expert_param
import distill_b08_session_v2 as ds
from distill_b08_session_v2 import OffloadSGD32, teacher_hidden, CKPT_DIR


def main():
    tok = BPETokenizer.load("data/chat/tokenizer.json")
    corpus = load_whole_corpus(tok)
    chat = [e for e in corpus if e["kind"] == "chat"]
    rest = [e for e in corpus if e["kind"] != "chat"]
    sampler = WholeSampler(rest + chat[:8000], seed=7)
    del corpus, chat, rest
    gc.collect()

    m, cfg = build_b08(vocab=5656)
    for pool in m.experts:
        for e in pool:
            e.evict()
    ck = torch.load(os.path.join(CKPT_DIR, "latest.pt"), map_location="cpu", weights_only=False)
    m.load_state_dict(ck["shared"], strict=False)
    ck_step = ck["step"]
    del ck
    shared = [p for p in m.parameters() if not is_expert_param(m, p)]
    from transformers import AutoModelForCausalLM, AutoTokenizer
    ttok = AutoTokenizer.from_pretrained(
        "/run/media/yahya/Hermes/models/qwen2.5-0.5b-instruct-original", local_files_only=True)
    teacher = AutoModelForCausalLM.from_pretrained(
        "/run/media/yahya/Hermes/models/qwen2.5-0.5b-instruct-original",
        torch_dtype=torch.float16, local_files_only=True).to(DEV).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    gc.collect()
    sproj = torch.nn.Linear(cfg.d_model, 896).to(DEV)
    torch.nn.init.orthogonal_(sproj.weight)
    opt_shared = torch.optim.SGD(shared + list(sproj.parameters()), lr=ds.LR)
    off = OffloadSGD32(m, lr=ds.LR)
    for k, v in torch.load(os.path.join(CKPT_DIR, "latest.pt"), map_location="cpu",
                           weights_only=False)["masters"].items():
        key = tuple(int(x) if x.isdigit() else x for x in k.split("|"))
        off.masters[key] = v.to(torch.float32).pin_memory()
    off.refresh_hosts()
    gc.collect()

    seg = {k: 0.0 for k in ("teacher", "fwdbwd", "gather", "offstep", "evict")}
    tot, toks = 0.0, 0
    T0 = time.time()
    for step in range(5):
        exs = []
        pool = sampler.by_kind["chat"] if step % 2 == 0 else sampler.by_kind["csqa"]
        if step % 2 == 0:
            for _ in range(20):
                e = pool[int(np.random.randint(0, len(pool)))]
                if len(e["ids"]) <= 2560:
                    exs = [e]
                    break
        else:
            exs = sampler.draw("csqa", 768)
        B = len(exs)
        Tb = max(len(e["ids"]) for e in exs)
        xi = np.zeros((B, Tb), dtype=np.int64)
        yi = np.zeros((B, Tb), dtype=np.int64)
        mi = np.zeros((B, Tb), dtype=np.float32)
        for b, e in enumerate(exs):
            L = len(e["ids"])
            xi[b, :L] = e["ids"]
            if L > 1:
                yi[b, :L - 1] = e["ids"][1:]
            yi[b, Tb - 1] = 2
            mi[b, :L - 1] = e["flags"][1:]
        x = torch.from_numpy(xi).to(DEV)
        y = torch.from_numpy(yi).to(DEV)
        mask = torch.from_numpy(mi).to(DEV)

        t = time.time()
        try:
            t_h = teacher_hidden(teacher, ttok, tok.decode(xi[0][:ds.T].tolist()))
        except Exception:
            t_h = None
        torch.cuda.synchronize()
        seg["teacher"] += time.time() - t

        t = time.time()
        for li in range(cfg.n_layers):
            off.gather_layer(li)
        torch.cuda.synchronize()
        seg["gather"] += time.time() - t

        t = time.time()
        logits, aux = m.forward_train(x, ret_hidden=True)
        ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), y.reshape(-1),
                             reduction="none")
        ce = (ce * mask.reshape(-1)).sum() / mask.sum().clamp_min(1.0)
        hid = torch.tensor(0.0, device=DEV)
        if t_h is not None:
            s_h = aux["hidden"][0].float()
            s_h = s_h / s_h.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            Tt, Ts = t_h.shape[0], s_h.shape[0]
            n = min(Tt, Ts)
            idx_t = (torch.arange(n, device=DEV).float() / n * Tt).long().clamp_max(Tt - 1)
            idx_s = (torch.arange(n, device=DEV).float() / n * Ts).long().clamp_max(Ts - 1)
            hid = F.mse_loss(sproj(s_h[idx_s]), t_h[idx_t])
        loss = ce + ds.HID_W * hid
        opt_shared.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(shared + list(sproj.parameters()), 1.0)
        opt_shared.step()
        torch.cuda.synchronize()
        seg["fwdbwd"] += time.time() - t

        t = time.time()
        off.step()
        torch.cuda.synchronize()
        seg["offstep"] += time.time() - t

        t = time.time()
        off.evict_all()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        seg["evict"] += time.time() - t

        dt = time.time() - T0 if step == 0 else None
        toks += int(mask.sum()) + B
        tot += (seg["teacher"] + seg["fwdbwd"] + seg["gather"] + seg["offstep"] +
                seg["evict"]) / (step + 1)
        print("step %d | %d tok | VRAM %.2f | seg-tot %.2fs"
              % (step, int(mask.sum()) + B, torch.cuda.memory_allocated() / 2**30,
                 sum(seg.values()) / (step + 1)))
        gc.collect()
    wall = time.time() - T0
    n = 5
    print("\n=== 5-STEP PROFILE (mean per step) | ckpt step %s ===" % ck_step)
    for k in ("teacher", "fwdbwd", "gather", "offstep", "evict"):
        print("  %-8s %6.2f s  (%4.1f%%)" % (k, seg[k] / n, 100 * seg[k] / sum(seg.values()) / n * n))
    print("  total   %6.2f s/step | %.1f tok/s | wall %.1f s" % (sum(seg.values()) / n,
                                                                 toks / wall, wall))
    print("  CPU: %s | nice: see launcher (taskset -c 5,11 nice -n 19)"
          % os.popen("nproc").read().strip())
    print("  VRAM now: %.2f GiB allocated (cap 3.4, law 3.8; card usable 5.62)"
          % (torch.cuda.memory_allocated() / 2**30))


if __name__ == "__main__":
    main()
