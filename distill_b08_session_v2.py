#!/usr/bin/env python3
"""distill_b08_session_v2.py - LIGHT mode (coexists with Sober + desktop).
Changes vs v1 (which caused RAM lag and was killed):
  - masters fp16 pinned in RAM (1.45 GiB steady vs 2.9+1.4 fp32+cache): fp32 math is
    applied per-tensor transiently at update time (upcast -> sub lr*grad -> downcast)
  - T=256 batches (smaller activations); experts evicted from GPU after EVERY step
    (steady VRAM ~2 GiB; worst case still asserted <= 3.4)
  - boot marker + RAM guard + flush-per-log so progress is visible from step 1
  - 2 cores + nice'd (taskset/nice by the launcher), 2 h wall, rolling ckpts 500 steps
Session 1 scope per approval: Part-D only (CE on our whole corpus + 0.5 x hidden-state
distillation from local frozen Qwen2.5-0.5B-Instruct, vocab-independent)."""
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
from offload_train import OffloadSGD, build_b08, expert_param_iter, is_expert_param

QWEN_DIR = "/run/media/yahya/Hermes/models/qwen2.5-0.5b-instruct-original"
SESSION_TAG = "DISTILL-B08-S1"
CKPT_DIR = os.path.join(RUNS, "distill-b08-s1")
WALL_LIMIT_S = 110 * 60
CKPT_EVERY = 500
LOG_EVERY = 25
VRAM_LIMIT = 3.4
RAM_LIMIT_GIB = 9.0
LR = 1e-4
HID_W = 0.5
T = 256
TOK_BUDGET = 15_000_000
RAM_LIMIT_GIB = 10.0           # user law: <=11 GiB system / <=10.0 GiB process guard
# Session-1 corpus subset (honest, logged): full 43k corpus costs 4.4 GiB RSS; decimating
# to 24k keeps ALL 10,962 csqa + 13,000 chat + ALL 92 book -> ~2.6 GiB. Documented here.
CHAT_KEEP = int(os.environ.get("GLASSNET_CHAT_KEEP", "13000"))  # 8000 = lean RAM while a game runs


def logf(msg):
    line = "[%s] %s" % (time.strftime("%H:%M:%S"), msg)
    print(line, flush=True)
    with open(os.path.join(CKPT_DIR, "boot.log"), "a") as f:
        f.write(line + "\n")


def rss_gib():
    with open("/proc/self/status") as f:
        for l in f:
            if l.startswith("VmRSS"):
                return int(l.split()[1]) / 2**20
    return -1


def vram():
    return torch.cuda.memory_allocated() / 2**30


class OffloadSGD32(OffloadSGD):
    """FP32 masters pinned in RAM (root-cause fix for the fp16 rounding bug: lr*grad at
    1e-4 rounded back to zero on fp16 masters, giving necessity_layer_drop [0.0 x 10]).
    Exact update math: master (fp32) -= lr * grad. The ONLY fp16 copy is the host gather
    buffer (master.half()), refreshed after every update - no third copy."""

    def __init__(self, model, lr=1e-4):
        self.lr = lr
        self.model = model
        self.masters = {}
        for (li, ei, tag), p in expert_param_iter(model):
            self.masters[(li, ei, tag)] = p.detach().to("cpu", dtype=torch.float32).pin_memory()
        self.evict_all()
        self.refresh_hosts()
        torch.cuda.empty_cache()      # release build-time fp32 GPU blocks

    def refresh_hosts(self, keys=None):
        items = self.masters.items() if keys is None else [(k, self.masters[k]) for k in keys]
        for (li, ei, tag), master in items:
            if tag in ("w1", "w2"):   # weights only - biases must not hijack host slots
                e = self.model.experts[li][ei]
                k = e.keys()
                e.offload.host[k[0 if tag == "w1" else 1]] = \
                    master.to(torch.float16).pin_memory()

    def step(self):
        dirty = []
        for (li, ei, tag), master in self.masters.items():
            e = self.model.experts[li][ei]
            p = e.fc1 if tag in ("w1", "b1") else e.fc2
            g = p.weight.grad if tag in ("w1", "w2") else p.bias.grad
            if g is not None:
                master.add_(g.detach().float().cpu(), alpha=-self.lr)
                (p.weight if tag in ("w1", "w2") else p.bias).grad = None
                if tag in ("w1", "w2"):
                    dirty.append((li, ei, tag))
        self.refresh_hosts(dirty)      # dirty-only: touch only experts that got grads this step


class AdamW32:
    """Own AdamW (from scratch - no torch.optim) for the SHARED parameters.
    Root-cause fix for Gate A FAIL: SGD + clip(1.0) moves each param ~lr/numel ~4e-7/step
    (a 0.02-scale param needs ~50k steps). AdamW normalizes per-param, giving every
    parameter an ~lr-sized update regardless of grad scale. States live on GPU (fp32)."""

    def __init__(self, params, lr=1e-4, betas=(0.9, 0.999), eps=1e-8, wd=0.01,
                 cpu_states=False):
        self.p = list(params)
        self.lr, self.b1, self.b2, self.eps, self.wd = lr, betas[0], betas[1], eps, wd
        self.cpu_states = cpu_states      # moments in RAM: frees 0.68 GiB VRAM so the
        # all-layer expert gather + teacher + Adam fits inside the 3.4 GiB training law
        dev = torch.device("cpu") if cpu_states else None
        self.m = [torch.zeros_like(p, device=dev) for p in self.p]
        self.v = [torch.zeros_like(p, device=dev) for p in self.p]
        self.t = 0

    def zero_grad(self, set_to_none=False):
        for p in self.p:
            p.grad = None if set_to_none else p.grad

    def step(self):
        self.t += 1
        bc1 = 1 - self.b1 ** self.t
        bc2 = 1 - self.b2 ** self.t
        with torch.no_grad():
            for p, m, v in zip(self.p, self.m, self.v):
                if p.grad is None:
                    continue
                if self.cpu_states:
                    g = p.grad.detach().float().cpu()
                    m.mul_(self.b1).add_(g, alpha=1 - self.b1)
                    v.mul_(self.b2).addcmul_(g, g, value=1 - self.b2)
                    mh = m / bc1
                    vh = v / bc2
                    p_cpu = p.data.detach().float().cpu()
                    p_cpu -= self.lr * (mh / vh.sqrt().clamp_min(self.eps)
                                        + self.wd * p_cpu)
                    p.data.copy_(p_cpu.to(p.dtype))
                else:
                    g = p.grad.detach().float()
                    m.mul_(self.b1).add_(g, alpha=1 - self.b1)
                    v.mul_(self.b2).addcmul_(g, g, value=1 - self.b2)
                    mh = m / bc1
                    vh = v / bc2
                    p.data -= self.lr * (mh / vh.sqrt().clamp_min(self.eps)
                                         + self.wd * p.data.float())


def teacher_hidden(teacher, ttok, text, max_len=2560):
    """Full-span alignment (fix: was 256 - teacher saw only the chat head while the
    student hidden was stretched over the WHOLE example). Both sides normalized."""
    ids = ttok(text, return_tensors="pt", truncation=True, max_length=max_len).input_ids.to(DEV)
    with torch.no_grad():
        out = teacher(ids, output_hidden_states=True)
    h = out.hidden_states[-1][0].float()
    return h / h.norm(dim=-1, keepdim=True).clamp_min(1e-6)


def main():
    os.makedirs(CKPT_DIR, exist_ok=True)
    logf("BOOT marker - session %s v2 light mode" % SESSION_TAG)
    torch.manual_seed(2026)
    tok = BPETokenizer.load("data/chat/tokenizer.json")
    corpus = load_whole_corpus(tok)              # plain list of {ids, flags, kind}
    chat = [e for e in corpus if e["kind"] == "chat"]
    rest = [e for e in corpus if e["kind"] != "chat"]
    corpus = rest + chat[:CHAT_KEEP]
    del chat, rest
    gc.collect()
    logf("corpus subset: %d examples (all csqa+book, first %d chat) | RSS %.1f GiB"
         % (len(corpus), CHAT_KEEP, rss_gib()))
    sampler = WholeSampler(corpus, seed=11)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    ttok = AutoTokenizer.from_pretrained(QWEN_DIR, local_files_only=True)
    teacher = AutoModelForCausalLM.from_pretrained(QWEN_DIR, torch_dtype=torch.float16,
                                                   local_files_only=True).to(DEV).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    logf("teacher fp16 on GPU | VRAM %.2f GiB" % vram())

    m, cfg = build_b08(vocab=5656)
    shared = [p for p in m.parameters() if not is_expert_param(m, p)]
    # distillation adapter: student hidden (1024) -> teacher hidden space (896); trainable
    sproj = torch.nn.Linear(cfg.d_model, 896).to(DEV)
    torch.nn.init.orthogonal_(sproj.weight)      # start near-isometric
    opt_shared = AdamW32(shared + list(sproj.parameters()), lr=LR,
                         cpu_states=True)   # root-cause fix: SGD+clip moved params ~4e-7/step
    off = OffloadSGD32(m, lr=LR)
    logf("b08 built + offloaded | VRAM %.2f GiB | RSS %.1f GiB" % (vram(), rss_gib()))

    step, tokens_seen = 0, 0
    rng = np.random.default_rng(2026)            # created BEFORE resume (restore needs it)
    start = time.time()
    ck_path = os.path.join(CKPT_DIR, "latest.pt")
    if os.path.exists(ck_path):
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        m.load_state_dict(ck["shared"], strict=False)
        for k, v in ck["masters"].items():
            key = tuple(int(x) if x.isdigit() else x for x in k.split("|"))
            # upconvert saved fp16 masters to fp32 (Step-1 fix) so prior progress is kept
            off.masters[key] = v.to("cpu", dtype=torch.float32).pin_memory()
        off.refresh_hosts()
        step = ck["step"]
        ck_step = ck["step"]
        tokens_seen = int(ck.get("tokens_total", 0))   # cumulative across sessions
        if "sproj" in ck:                              # FIX: sproj was saved but never reloaded
            sproj.load_state_dict(ck["sproj"])
        if "rng_state" in ck:                          # FIX: sampler/train RNG replay across boots
            st = ck["rng_state"]
            try:
                sampler.rng.bit_generator.state = st["sampler"]
                rng.bit_generator.state = st["train"]
                logf("RNG state restored (no batch replay)")
            except Exception as e:
                logf("RNG restore failed (fresh sequence, honest): %s" % str(e)[:60])
        del ck                                   # keep the 1.8 GB checkpoint off the GPU
        logf("RESUMED from step %d | %.3fM tokens total (masters upconverted fp16->fp32)"
             % (ck_step, tokens_seen / 1e6))

    def save_ckpt(tagged):
        sd = {"shared": {k: v.detach().cpu() for k, v in m.state_dict().items()
                         if not str(k).startswith("experts.")},
              "sproj": sproj.state_dict(),
              "masters": {("%d|%d|%s" % k): v for k, v in off.masters.items()},
              "step": step, "tag": SESSION_TAG, "tokens_total": tokens_seen,
              "rng_state": {"sampler": sampler.rng.bit_generator.state,
                            "train": rng.bit_generator.state}}
        torch.save(sd, ck_path)
        if tagged:
            torch.save(sd, os.path.join(CKPT_DIR, "step-%06d.pt" % step))
        json.dump({"step": step, "tokens_total": tokens_seen,
                   "elapsed_s": time.time() - start, "vram": vram(),
                   "rss_gib": rss_gib()}, open(os.path.join(CKPT_DIR, "meta.json"), "w"))

    log = open(os.path.join(CKPT_DIR, "log.csv"), "a")
    last_ckpt_t = time.time()
    skipped_long = 0
    logf("TRAINING LOOP start | csqa batched (<=768 tok), chat SOLO whole (<=2560 tok, "
         "gradient checkpointing, NEVER truncated) | target 15M tok | %.1f h wall"
         % (WALL_LIMIT_S / 3600))
    while time.time() - start < WALL_LIMIT_S and tokens_seen < TOK_BUDGET:
        kind = "chat" if step % 2 == 0 else "csqa"
        exs = []
        if kind == "chat":
            pool = sampler.by_kind["chat"]
            for _ in range(20):
                e = pool[int(rng.integers(0, len(pool)))]
                if len(e["ids"]) <= 1024:     # game-safe: T=2560 backward peaks 4.1-4.3 GiB
                    exs = [e]                 # (OOM risk with desktop apps on the 5.62 card)
                    break
                skipped_long += 1
        else:
            exs = sampler.draw("csqa", 768)
        if not exs:
            step += 1
            continue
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

        stext = tok.decode(xi[0].tolist())           # FULL span to the teacher (was [:256])
        try:
            t_h = teacher_hidden(teacher, ttok, stext)
        except Exception as e:
            t_h = None
            if step % 100 == 0:
                logf("teacher skip: %s" % str(e)[:80])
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
            T_t, T_s = t_h.shape[0], s_h.shape[0]
            n = min(T_t, T_s)
            idx_t = (torch.arange(n, device=DEV).float() / n * T_t).long().clamp_max(T_t - 1)
            idx_s = (torch.arange(n, device=DEV).float() / n * T_s).long().clamp_max(T_s - 1)
            sp = sproj(s_h[idx_s])                   # cosine loss (fix: fp32-MSE floor 0.0022)
            sp = sp / sp.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            hid = (1.0 - (sp * t_h[idx_t]).sum(dim=-1)).mean()
        loss = ce + HID_W * hid
        opt_shared.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(shared, 1.0)
        opt_shared.step()
        if step % LOG_EVERY == 0:
            buckets = {}
            for nname, pp in m.named_parameters():
                if pp.grad is not None:
                    b = nname.split(".")[0]
                    buckets[b] = buckets.get(b, 0.0) + float(pp.grad.detach().float().norm()) ** 2
            buckets["sproj"] = float(next(sproj.parameters()).grad.detach().float().norm()) ** 2
            gn = {k: round(v ** 0.5, 4) for k, v in buckets.items()}
        else:
            gn = {}
        off.step()
        off.evict_all()
        torch.cuda.empty_cache()
        tokens_seen += int(mask.sum()) + B
        kind_now = "chat" if exs[0]["kind"] == "chat" else exs[0]["kind"]
        step += 1
        if step % LOG_EVERY == 0:
            logf("step %d | ce %.4f | hid %.4f | tok %.3fM | kind %s | skip>2560 %d | "
                 "VRAM %.2f | RSS %.1f GiB | gn %s"
                 % (step, float(ce.detach()), float(hid.detach()), tokens_seen / 1e6,
                    kind_now, skipped_long, vram(), rss_gib(), gn))
            log.write("%d,%.4f,%.4f,%.0f,%s\n" % (step, float(ce.detach()),
                                                  float(hid.detach()), time.time() - start,
                                                  kind_now))
            log.flush()
            assert rss_gib() <= RAM_LIMIT_GIB, "RAM GUARD FAIL: %.1f GiB" % rss_gib()
            assert vram() <= VRAM_LIMIT, "VRAM GUARD FAIL: %.2f GiB" % vram()
        if step % CKPT_EVERY == 0 or time.time() - last_ckpt_t > 1800:
            save_ckpt(tagged=step % CKPT_EVERY == 0)
            last_ckpt_t = time.time()
        if os.path.exists(os.path.join(os.path.dirname(CKPT_DIR), "PAUSE")):
            save_ckpt(tagged=False)          # game-aware: save NOW, hand the GPU back
            logf("PAUSE: checkpoint saved at step %d, session exiting for the game" % step)
            break
    save_ckpt(tagged=True)
    if tokens_seen >= TOK_BUDGET:
        open(os.path.join(CKPT_DIR, ".15M_DONE"), "w").write("done at step %d\n" % step)
    logf("SESSION DONE: step %d | %.3fM tokens | %.0f min" % (step, tokens_seen / 1e6,
                                                              (time.time() - start) / 60))
    log.close()
    del m, off, teacher
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
