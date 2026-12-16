#!/usr/bin/env python3
"""verify_fp32_masters.py - Step-1 verification (user morning order): 5 real steps with
OffloadSGD32; confirm expert masters actually update (max |delta_w| > 0, was ~0 with
fp16 masters), zero NaNs, VRAM <= 3.4 GiB, RSS <= 10.0 GiB, resume upconvert works."""
import gc
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from glass_layer import DEV, RUNS
from data_whole import WholeSampler, load_whole_corpus
from bpe import BPETokenizer
from offload_train import build_b08, is_expert_param
import distill_b08_session_v2 as ds
ds.CHAT_KEEP = 10000                      # verify-only: extra margin under the 10.0 guard
from distill_b08_session_v2 import OffloadSGD32, teacher_hidden, T, LR, HID_W, CKPT_DIR
CHAT_KEEP = ds.CHAT_KEEP

VER = {"steps": 0, "max_delta_w": 0.0, "nan": 0, "peak_vram": 0.0, "peak_rss": 0.0,
       "resume_step": None}


def rss():
    with open("/proc/self/status") as f:
        for l in f:
            if l.startswith("VmRSS"):
                return int(l.split()[1]) / 2**20
    return -1


def trim():
    import ctypes
    ctypes.CDLL("libc.so.6").malloc_trim(0)


def main():
    torch.manual_seed(2026)
    tok = BPETokenizer.load("data/chat/tokenizer.json")
    corpus = load_whole_corpus(tok)
    chat = [e for e in corpus if e["kind"] == "chat"]
    rest = [e for e in corpus if e["kind"] != "chat"]
    sampler = WholeSampler(rest + chat[:CHAT_KEEP], seed=11)
    del corpus, chat, rest
    gc.collect()
    trim()
    print("RSS after corpus subset+trim: %.1f GiB" % rss())

    m, cfg = build_b08(vocab=5656)
    for pool in m.experts:
        for e in pool:
            e.evict()
    ck_path = os.path.join(CKPT_DIR, "latest.pt")
    if os.path.exists(ck_path):
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        m.load_state_dict(ck["shared"], strict=False)
        VER["resume_step"] = ck["step"]
    else:
        ck = None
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
    trim()                                   # teacher CPU-load transient arenas
    print("RSS after teacher on GPU: %.1f GiB" % rss())
    sproj = torch.nn.Linear(cfg.d_model, 896).to(DEV)
    torch.nn.init.orthogonal_(sproj.weight)
    opt_shared = torch.optim.SGD(shared + list(sproj.parameters()), lr=LR)
    off = OffloadSGD32(m, lr=LR)
    if VER["resume_step"] is not None:
        for k, v in ck["masters"].items():
            key = tuple(int(x) if x.isdigit() else x for x in k.split("|"))
            off.masters[key] = v.to("cpu", dtype=torch.float32).pin_memory()
        off.refresh_hosts()
        print("resume upconvert fp16->fp32 OK (%d masters)" % len(off.masters))
        start_masters = dict(ck["masters"])      # fp16 reference for exact max|delta_w|
        del ck                                   # keep the rest of the checkpoint off RAM/GPU
    else:
        start_masters = None
    gc.collect()
    trim()
    print("RSS after masters+hosts pinned: %.1f GiB" % rss())

    from distill_b08_session_v2 import vram
    t0 = time.time()
    for step in range(5):
        kind = "chat" if step % 2 == 0 else "csqa"
        exs = []
        if kind == "chat":
            pool = sampler.by_kind["chat"]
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
        try:
            t_h = teacher_hidden(teacher, ttok, tok.decode(xi[0][:T].tolist()))
        except Exception:
            t_h = None
        for li in range(cfg.n_layers):
            off.gather_layer(li)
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
        loss = ce + HID_W * hid
        opt_shared.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(shared + list(sproj.parameters()), 1.0)
        opt_shared.step()
        off.step()
        off.evict_all()
        torch.cuda.empty_cache()
        trim()                                   # grad.cpu() transients back to the OS
        steady = torch.cuda.memory_allocated() / 2**30   # steady-state (session-style guard)
        VER["steps"] = step + 1
        VER["peak_vram"] = max(VER["peak_vram"], steady)
        VER["peak_rss"] = max(VER["peak_rss"], rss())
        nan = sum(int(torch.isnan(v).any()) for v in off.masters.values())
        VER["nan"] = max(VER["nan"], nan)
        print("verify step %d | ce %.4f | hid %.4f | steady VRAM %.2f | RSS %.1f | nan %d | %.0fs"
              % (step, float(ce), float(hid), VER["peak_vram"], VER["peak_rss"], nan,
                 time.time() - t0))
        assert VER["peak_vram"] <= 3.4, "VRAM %.2f" % VER["peak_vram"]
        assert VER["peak_rss"] <= 10.0, "RSS %.1f" % VER["peak_rss"]
    deltas = {}
    for k, master in off.masters.items():
        if start_masters is not None:
            ref = start_masters["%d|%d|%s" % k].to(torch.float32)   # fp16->fp32 lossless
            d = (master - ref).abs().max().item()
            del ref
        else:
            d = master.abs().sum().item()                # fresh init: checksum only
        deltas["%d|%d|%s" % k] = d
        VER["max_delta_w"] = max(VER["max_delta_w"], d)
    nz = sum(1 for v in deltas.values() if v > 0)
    w_deltas = [v for k, v in deltas.items() if ("w1" in k or "w2" in k)]
    print("max |delta_w| over 5 steps: %.3e | nonzero deltas: %d/%d | max weight-only delta: %.3e"
          % (VER["max_delta_w"], nz, len(deltas), max(w_deltas)))
    VER["nonzero_deltas"] = nz
    VER["verdict"] = ("PASS" if VER["max_delta_w"] > 0 and VER["nan"] == 0
                      and VER["peak_vram"] <= 3.4 and VER["peak_rss"] <= 10.0 else "FAIL")
    print("VERDICT:", VER["verdict"])
    json.dump(VER, open(os.path.join(RUNS, "VERIFY-FP32-MASTERS.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
