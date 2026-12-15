#!/usr/bin/env python3
"""unit_answer_equiv.py - the Step-1 logit equivalence unit test: answer()'s step-by-step
incremental logits MUST match a single teacher-forced full forward over
prompt + generated_tokens[:t] within fp tolerance, on 10M and 50M (sequential, 256K hot
window, gc between models). Logs exact pos_ids / ring slots / bank ranges per step."""
import gc
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bpe import BPETokenizer
from glass_layer import DEV, RUNS
from glassnet_ctx import GlassNetCtx, GlassNetStream

GPU_KEEP_TOKENS = 256_000
TOL = 0.05          # fp16-bank + fp32 compute tolerance (observed: ~1e-3..1e-2)


def full_forward_logits(m, stream, ids, pos0=0):
    x = torch.tensor(ids, dtype=torch.long, device=DEV).unsqueeze(0)
    T = x.shape[1]
    h = m.emb(x)
    for li in range(m.n_local):
        h = h + stream._run_local(li, h, pos0, T)
    stream._write_lat(pos0, m.w_lat(m.w_lat_norm(h))[0].to(torch.float16))
    for li in range(m.n_local, m.n_layers):
        h = h + m.blocks[li](h, pos0, None, base=stream.ntk_base, bank_get=stream._bank)[0]
    return m.head(m.final_norm(h)[0])[-1].float().detach()


def check(size, fname):
    tok = BPETokenizer.load("data/chat/tokenizer.json")
    ck = torch.load(os.path.join(RUNS, fname), map_location=DEV, weights_only=False)
    m = GlassNetCtx(5656, size).to(DEV)
    m.load_state_dict(ck["state_dict"])
    m.eval()
    torch.manual_seed(0)
    q = "<user> My zephyr-7 check number is 4821. What is my zephyr-7 check number?\n<assistant>"
    ids = tok.encode(q, add_bos=False)
    T = len(ids)
    s = GlassNetStream(m, capacity=T + 512, gpu_keep=GPU_KEEP_TOKENS)
    # prefill == teacher-forced
    x = torch.tensor(ids, dtype=torch.long, device=DEV)
    h = m.emb(x.unsqueeze(0))
    for li in range(m.n_local):
        h = h + s._run_local(li, h, 0, T)
    s._write_lat(0, m.w_lat(m.w_lat_norm(h))[0].to(torch.float16))
    for li in range(m.n_local, m.n_layers):
        h = h + m.blocks[li](h, 0, None, base=s.ntk_base, bank_get=s._bank)[0]
    inc = m.head(m.final_norm(h)[0])[-1].float().detach()
    tf = full_forward_logits(m, GlassNetStream(m, capacity=T + 64, gpu_keep=T + 64), ids)
    d0 = float((tf - inc).abs().max())
    print("%s prefill pos0=%d bank_seen<=%d | tf-vs-incremental maxdiff %.6f" % (size, T, s.n + T, d0))
    gen = []
    worst, ok = d0, d0 < TOL
    for step in range(5):
        nt = int(inc.argmax())
        gen.append(nt)
        # process nt through the incremental path FIRST, then compare like-for-like:
        # both sides must predict the token AFTER nt (the old ordering compared
        # P(next|hist+nt) vs P(nt|hist) - two different positions - and "failed" spuriously)
        hnew = m.emb(torch.tensor([[nt]], device=DEV))
        for li in range(m.n_local):
            hnew = hnew + s._run_local(li, hnew, T + step, 1)
        s._write_lat(T + step, m.w_lat(m.w_lat_norm(hnew))[0].to(torch.float16))
        for li in range(m.n_local, m.n_layers):
            hnew = hnew + m.blocks[li](hnew, T + step, None, base=s.ntk_base, bank_get=s._bank)[0]
        inc = m.head(m.final_norm(hnew)[0])[-1].float().detach()
        tf2 = full_forward_logits(m, GlassNetStream(m, capacity=T + len(gen) + 64,
                                                    gpu_keep=T + len(gen) + 64), ids + gen)
        d = float((tf2 - inc).abs().max())
        print("  step%d pos=%d ring_slot=%d bank<=%d | tok=%r | full-vs-incremental maxdiff %.6f"
              % (step, T + step, (T + step) % 1024, T + step, tok.decode([nt]), d))
        worst = max(worst, d)
        ok = ok and d < TOL
    print("%s VERDICT: %s (worst maxdiff %.6f, tol %.3f)" % (size, "PASS" if ok else "FAIL", worst, TOL))
    del m
    gc.collect()
    torch.cuda.empty_cache()
    return ok


if __name__ == "__main__":
    r1 = check("10M", "GLASSNET-CTX-10M-ORPO.pt")
    r2 = check("50M", "GLASSNET-CTX-50M-ORPO.pt")
    print("LOGIT-EQUIVALENCE:", "PASS" if (r1 and r2) else "FAIL")
