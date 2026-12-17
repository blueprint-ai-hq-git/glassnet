#!/usr/bin/env python3
"""gate_talk.py - GATE A (user order): prove the FIXED pipeline can overfit a tiny clean
English set and SPEAK. Separate run dir lens/runs/b08-talk-gate/ - NEVER touches
distill-b08-s1/latest.pt. PASS: train CE < 2.5 AND readable free-running English."""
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
from distill_b08_session_v2 import OffloadSGD32, teacher_hidden, QWEN_DIR, AdamW32

GATE_DIR = os.path.join(RUNS, "b08-talk-gate")
LR = float(os.environ.get("GATE_LR", "1e-3"))
MAX_MIN = float(os.environ.get("GATE_MIN", "15"))

FACTS = [
    ("The capital of France is", " Paris."),
    ("12 + 7 =", " 19."),
    ("What color is the sky on a clear day?", " Blue."),
    ("How many legs does a spider have?", " Eight."),
]


def make_gate_set(tok, chat_pool):
    short = sorted(chat_pool, key=len)[:4000]
    picked, out = [], []
    for e in short:
        if len(e["ids"]) <= 400:
            picked.append(e)
            out.append(e)
        if len(out) == 16:
            break
    for q, a in FACTS:
        w = tok.encode("<user> " + q, add_bos=False)
        ans = tok.encode("<assistant>" + a + "<eos>", add_bos=False)
        out.append({"ids": w + ans, "flags": [0.0] * len(w) + [1.0] * len(ans), "kind": "chat"})
    print("gate set: %d real short chats + %d facts" % (len(picked), len(FACTS)))
    for e in out[:3]:
        print("  ex: %r" % tok.decode(e["ids"][:120]))
    return out


def main():
    os.makedirs(GATE_DIR, exist_ok=True)
    torch.manual_seed(2026)
    tok = BPETokenizer.load("data/chat/tokenizer.json")
    corpus = load_whole_corpus(tok)
    chat_pool = [e for e in corpus if e["kind"] == "chat"]
    del corpus
    gate = make_gate_set(tok, chat_pool)
    del chat_pool
    gc.collect()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    ttok = AutoTokenizer.from_pretrained(QWEN_DIR, local_files_only=True)
    teacher = AutoModelForCausalLM.from_pretrained(QWEN_DIR, torch_dtype=torch.float16,
                                                   local_files_only=True).to(DEV).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    m, cfg = build_b08(vocab=5656)
    shared = [p for p in m.parameters() if not is_expert_param(m, p)]
    sproj = torch.nn.Linear(cfg.d_model, 896).to(DEV)
    torch.nn.init.orthogonal_(sproj.weight)
    opt_shared = AdamW32(shared + list(sproj.parameters()), lr=float(
        os.environ.get("GATE_ADAM_LR", "1e-4")))   # own AdamW: per-param ~lr updates
    print("shared optimizer: AdamW32 lr %s (SGD+clip root-cause fix)"
          % os.environ.get("GATE_ADAM_LR", "1e-4"))
    off = OffloadSGD32(m, lr=LR)
    print("GATE A start | lr %g | dir %s" % (LR, GATE_DIR))

    rng = np.random.default_rng(7)
    t0 = time.time()
    step, best = 0, 9e9
    hist = []
    while time.time() - t0 < MAX_MIN * 60:
        ex = gate[int(rng.integers(0, len(gate)))]
        ids = ex["ids"]
        x = torch.tensor([ids[:-1]], device=DEV)
        y = torch.tensor([ids[1:]], device=DEV)
        mask = torch.tensor(ex["flags"][1:], device=DEV)
        try:
            t_h = teacher_hidden(teacher, ttok, tok.decode(x[0].tolist()))
        except Exception:
            t_h = None
        for li in range(cfg.n_layers):
            off.gather_layer(li)
        logits, aux = m.forward_train(x, ret_hidden=True)
        ce = F.cross_entropy(logits[0].float(), y[0], reduction="none")
        ce = (ce * mask).sum() / mask.sum().clamp_min(1.0)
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
            print("step %d | NON-FINITE loss - skipping (NaN law)" % step)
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
            v = float(ce.detach())
            hist.append((step, round(v, 4)))
            print("step %d | ce %.4f | hid %.4f | VRAM %.2f | %.0fs"
                  % (step, v, float(hid.detach()), torch.cuda.memory_allocated() / 2**30,
                     time.time() - t0), flush=True)
            best = min(best, v)
        if step % 100 == 0:
            for probe in ("The capital of France is", "12 + 7 ="):
                gen = torch.tensor([tok.encode("<user> " + probe, add_bos=False)], device=DEV)
                seen = []
                for _ in range(30):
                    with torch.no_grad():
                        lg, _ = m.forward_train(gen)
                    nl = lg[0, -1].float().clone()
                    for t in seen[-8:]:
                        nl[t] /= 1.15
                    nt = int(torch.multinomial(torch.softmax(nl / 0.7, -1), 1))
                    if nt == 2:
                        break
                    seen.append(nt)
                    gen = torch.cat([gen, torch.tensor([[nt]], device=DEV)], dim=1)
                print("  GEN[%s]: %r" % (probe, tok.decode(gen[0].tolist())[-160:]), flush=True)
        if best < 2.5 and step >= 200:
            break
    print("\nGATE A RESULT: steps %d | best CE %.4f | %s"
          % (step, best, "PASS CANDIDATE" if best < 2.5 else "NOT PASSED YET"))
    json.dump({"steps": step, "best_ce": best, "hist": hist, "lr": LR},
              open(os.path.join(GATE_DIR, "gate_meta.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
