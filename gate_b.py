#!/usr/bin/env python3
"""gate_b.py - GATE B (user order): resume the REAL checkpoint (step 2967) with ALL fixes
(AdamW32 shared + OffloadSGD32 experts + RNG fresh-no-replay + full-span cosine teacher +
sproj reload + dirty-only refresh), train on the real corpus, and evaluate FIXED held-out
val_ce_chat / val_ce_csqa every 50 steps. Never writes distill-b08-s1 checkpoints."""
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
import data_whole as dw
from data_whole import WholeSampler
from bpe import BPETokenizer
from offload_train import build_b08, is_expert_param, expert_param_iter
from distill_b08_session_v2 import OffloadSGD32, teacher_hidden, QWEN_DIR, AdamW32

CKPT_DIR = os.path.join(RUNS, "distill-b08-s1")
GB_DIR = os.path.join(RUNS, "b08-talk-gate")
ADAM_LR = float(os.environ.get("GATE_ADAM_LR", "1e-4"))
MAX_MIN = float(os.environ.get("GATE_MIN", "18"))
PROBES = [
    "The capital of France is",
    "12 + 7 =",
    "<user> hi, how are you today?<assistant>",
    "<user> Explain in one sentence what water is.<assistant>",
]


def val_ce(m, off, tok, pool, tag, cfg):
    tot, n = 0.0, 0
    for e in pool:
        x = torch.tensor([e["ids"][:-1]], device=DEV)
        y = torch.tensor([e["ids"][1:]], device=DEV)
        mask = torch.tensor(e["flags"][1:], device=DEV)
        m.eval()
        for li in range(cfg.n_layers):
            off.gather_layer(li)
        with torch.no_grad():
            lg = m.forward_train(x)[0]
            ce = F.cross_entropy(lg[0].float(), y[0], reduction="none")
            tot += float(((ce * mask).sum() / mask.sum().clamp_min(1.0)).detach())
        n += 1
    m.train()
    off.evict_all()
    torch.cuda.empty_cache()
    v = tot / max(1, n)
    print("  val_ce_%s = %.4f (%d held-out)" % (tag, v, n), flush=True)
    return v


def main():
    os.makedirs(GB_DIR, exist_ok=True)
    torch.manual_seed(2026)
    tok = BPETokenizer.load("data/chat/tokenizer.json")
    # LEAN LOAD (game-safe): only the FIRST 8016 chats (train+holdout) + csqa, NO books.
    # Full-corpus load peaked 10.1 GiB RSS and lagged the user's match - never again.
    import ctypes
    ids = np.load(os.path.join(dw.CHAT, "train_ids.npy"))
    flg = np.load(os.path.join(dw.CHAT, "train_flags.npy"))
    ends = np.where(ids == dw.EOS)[0] + 1
    chat_all, start = [], 0
    for e in ends:
        if e - start > 24:
            chat_all.append({"ids": ids[start:e].tolist(),
                             "flags": flg[start:e].astype(float).tolist(), "kind": "chat"})
            if len(chat_all) >= 8016:
                break
        start = int(e)
    del ids, flg, ends
    gc.collect()
    val_chat, train_chat = chat_all[-16:], chat_all[:-16]
    csqa_all, cache = [], {}
    for it in dw.fetch_csqa():
        key = it["q"][:16]
        if key not in cache:
            cache[key] = (tok.encode("<user> " + it["q"], add_bos=False),
                          tok.encode("<assistant> " + it["a"], add_bos=False))
        w, a = cache[key]
        csqa_all.append({"ids": w + a + [dw.EOS],
                         "flags": [0.0] * len(w) + [1.0] * len(a) + [0.0], "kind": "csqa"})
    del cache
    gc.collect()
    ctypes.CDLL("libc.so.6").malloc_trim(0)
    val_csqa, train_csqa = csqa_all[-16:], csqa_all[:-16]
    sampler = WholeSampler(train_chat + train_csqa, seed=29)
    print("gate B data: train %d chats + %d csqa | val: 16+16 held out"
          % (len(train_chat), len(train_csqa)))

    from transformers import AutoModelForCausalLM, AutoTokenizer
    ttok = AutoTokenizer.from_pretrained(QWEN_DIR, local_files_only=True)
    teacher = AutoModelForCausalLM.from_pretrained(QWEN_DIR, torch_dtype=torch.float16,
                                                   local_files_only=True).to(DEV).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    m, cfg = build_b08(vocab=5656)
    for pool in m.experts:
        for e in pool:
            e.evict()
    off = OffloadSGD32(m, lr=1e-4)      # construct FIRST - init would otherwise snapshot
    # the evicted empty weights as masters and stage 1-D empty hosts (today's crash)
    ck = torch.load(os.path.join(CKPT_DIR, "latest.pt"), map_location="cpu", weights_only=False)
    m.load_state_dict(ck["shared"], strict=False)
    ck_step = ck["step"]
    sproj0 = ck.get("sproj")
    masters = {tuple(int(x) if x.isdigit() else x for x in k.split("|")): v
               for k, v in ck["masters"].items()}
    del ck
    for (li, ei, tag), _ in expert_param_iter(m):
        off.masters[(li, ei, tag)] = masters[(li, ei, tag)].float()
    off.refresh_hosts()                 # fp16 hosts staged from the REAL fp32 masters
    del masters
    gc.collect()
    shared = [p for p in m.parameters() if not is_expert_param(m, p)]
    sproj = torch.nn.Linear(cfg.d_model, 896).to(DEV)
    torch.nn.init.orthogonal_(sproj.weight)
    if sproj0:
        sproj.load_state_dict(sproj0)
        print("sproj reloaded from ckpt (fix verified live)")
    opt_shared = AdamW32(shared + list(sproj.parameters()), lr=ADAM_LR, cpu_states=True)
    print("GATE B start | from ckpt step %s | AdamW32 lr %g | SGD32 experts lr 1e-4"
          % (ck_step, ADAM_LR))

    base = {"chat": val_ce(m, off, tok, val_chat, "chat", cfg), "csqa": val_ce(m, off, tok, val_csqa, "csqa", cfg)}
    print("BASELINE val (before): " + json.dumps(base))
    torch.cuda.empty_cache()
    gc.collect()
    print("pre-loop VRAM: allocated %.2f | reserved %.2f | cap %.2f"
          % (torch.cuda.memory_allocated() / 2**30,
             torch.cuda.memory_reserved() / 2**30, 3.4))
    rng = np.random.default_rng(11)
    t0, step = time.time(), 0
    hist = [(-1, base["chat"], base["csqa"])]
    while time.time() - t0 < MAX_MIN * 60:
        exs = []
        if step % 2 == 0:
            for _ in range(20):
                e = sampler.by_kind["chat"][int(rng.integers(0, len(sampler.by_kind["chat"])))]
                if len(e["ids"]) <= 1024:      # game-safe cap: T=2560 stacks 4.6 GiB with
                    exs = [e]                  # desktop apps on the card (OOM at 15:09)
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
            t_h = teacher_hidden(teacher, ttok, tok.decode(x[0].tolist()))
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
            it = (torch.arange(n, device=DEV).float() / n * Tt).long().clamp_max(Tt - 1)
            iS = (torch.arange(n, device=DEV).float() / n * Ts).long().clamp_max(Ts - 1)
            sp = sproj(s_h[iS])
            sp = sp / sp.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            hid = (1.0 - (sp * t_h[it]).sum(dim=-1)).mean()
        loss = ce + 0.5 * hid
        if not torch.isfinite(loss):
            opt_shared.zero_grad(set_to_none=True)
            continue
        opt_shared.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(shared + list(sproj.parameters()), 1.0)
        opt_shared.step()
        off.step()
        off.evict_all()
        torch.cuda.empty_cache()
        step += 1
        if step % 10 == 0:
            print("step %d | ce %.4f | hid %.4f | VRAM %.2f | %.0fs"
                  % (step, float(ce.detach()), float(hid.detach()),
                     torch.cuda.memory_allocated() / 2**30, time.time() - t0), flush=True)
        if step % 50 == 0:
            vc = val_ce(m, off, tok, val_chat, "chat", cfg)
            vq = val_ce(m, off, tok, val_csqa, "csqa", cfg)
            hist.append((step, vc, vq))
            torch.cuda.empty_cache()
        if step >= 60 and hist[-1][1] < base["chat"] - 0.3:
            print("early verdict available: val_ce_chat dropping clearly")
    final = {"chat": val_ce(m, off, tok, val_chat, "chat", cfg), "csqa": val_ce(m, off, tok, val_csqa, "csqa", cfg)}
    print("FINAL val (after %d steps): " % step + json.dumps(final))
    print("VAL HISTORY: " + json.dumps(hist))
    reps = []
    for probe in PROBES:
        gen = torch.tensor([tok.encode("<user> " + probe if "<user>" not in probe else probe,
                                       add_bos=False)], device=DEV)
        seen = []
        for _ in range(60):
            with torch.no_grad():
                lg = m.forward_train(gen)[0]
            nl = lg[0, -1].float().clone()
            for t in seen[-8:]:
                nl[t] /= 1.15
            nt = int(torch.multinomial(torch.softmax(nl / 0.7, -1), 1))
            if nt == 2:
                break
            seen.append(nt)
            gen = torch.cat([gen, torch.tensor([[nt]], device=DEV)], dim=1)
        out = tok.decode(gen[0].tolist())
        reps.append({probe: out})
        print("  GEN[%s]: %r" % (probe, out[-200:]), flush=True)
    json.dump({"ckpt_step": ck_step, "steps": step, "base": base, "final": final,
               "hist": hist, "replies": reps, "adam_lr": ADAM_LR},
              open(os.path.join(GB_DIR, "gate_b.json"), "w"), indent=1)
    print("GATE B DONE | val_ce_chat %.4f -> %.4f | val_ce_csqa %.4f -> %.4f"
          % (base["chat"], final["chat"], base["csqa"], final["csqa"]))


if __name__ == "__main__":
    main()
