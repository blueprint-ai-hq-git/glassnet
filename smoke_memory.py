#!/usr/bin/env python3
"""smoke_memory.py - solo OOM smoke for 10M & 50M: 10 mixed steps (<=6,144 padded tokens),
a slabbed-CE 19,681-token forward_train pass, and the REAL stream-path pass over a whole
19,681-token chapter (chunked stream_train_step, the actual Stage-A long-example path)."""
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import glassnet_ctx as G
from glass_layer import DEV
from glassnet_ctx import stream_train_step

EOS = 2  # the same EOS id used by the BPE corpus (glass_layer/const id 2)

MAXLEN = 19681


def slab_ce(logits, y, slab=4096):
    """CE over time slabs: forward slices freed per slab; backward keeps only fp16 grad slabs."""
    T = logits.shape[1]
    tot = logits.new_zeros((), dtype=torch.float32)
    for s0 in range(0, T, slab):
        s1 = min(s0 + slab, T)
        tot = tot + F.cross_entropy(logits[0, s0:s1].float(), y[0, s0:s1], reduction="sum")
    return tot / T


def one_pass(m, opt, T, B=1, train=True):
    x = torch.randint(6, 5000, (B, T), device=DEV)
    y = torch.randint(6, 5000, (B, T), device=DEV)
    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=True):
        logits, _ = m.forward_train(x)
        loss = slab_ce(logits, y)
    if opt is not None:
        opt.zero_grad(set_to_none=True)
    loss.backward()
    if train and opt is not None:
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
    return float(loss.detach())


def stream_pass(m, N):
    """Real long-example training path: ingest+train a whole N-token example in 512 chunks."""
    st = G.GlassNetStream(m, capacity=N + 512, gpu_keep=N + 512)
    st.m.train()
    opt = torch.optim.AdamW(m.parameters(), 1e-4)
    ids = list(np.random.default_rng(7).integers(6, 5000, N))
    n = 0
    for c0 in range(0, N, 512):
        chunk = ids[c0:c0 + 512]
        tg = ids[c0 + 1:c0 + 512 + 1] + [EOS]
        lm = [1.0] * len(chunk)
        lv, _ = stream_train_step(m, st, chunk, tg[:len(chunk)], lm, ret_out=False)
        n += 1
        if n % 10 == 0:
            torch.cuda.empty_cache()
    del st
    torch.cuda.empty_cache()
    return n


def run(size, fwd_len=MAXLEN):
    torch.cuda.reset_peak_memory_stats()
    m = G.GlassNetCtx(5656, size).to(DEV)
    opt = torch.optim.AdamW(m.parameters(), 1e-4)
    rng = np.random.default_rng(5)
    losses = []
    for i in range(10):
        T = int(rng.choice([512, 1024, 2048, 4096, 6144]))
        losses.append(one_pass(m, opt, T))
    peak1 = torch.cuda.max_memory_allocated() / 2**30
    del opt                                                              # free AdamW state for the big pass
    torch.cuda.empty_cache()
    loss_big = one_pass(m, None, fwd_len)
    peak2 = torch.cuda.max_memory_allocated() / 2**30
    chunks = stream_pass(m, MAXLEN)
    peak3 = torch.cuda.max_memory_allocated() / 2**30
    ok = all(np.isfinite(l) for l in losses) and np.isfinite(loss_big)
    print("%s | 10 steps OK (peak %.2f GiB) | big %d-tok fwd loss %.4f (peak %.2f GiB) | stream %d chunks over %d tok OK (peak %.2f GiB) | %s"
          % (size, peak1, fwd_len, loss_big, peak2, chunks, MAXLEN, peak3, "PASS" if ok else "FAIL"))
    del m
    torch.cuda.empty_cache()
    return ok


if __name__ == "__main__":
    r1 = run("10M", fwd_len=MAXLEN)
    r2 = run("50M", fwd_len=12288)     # 50M direct-pass ceiling; the FULL 19,681-token chapter
    print("SMOKE VERDICT:", "PASS" if (r1 and r2) else "FAIL")   # trains whole via the stream path below
    sys.exit(0 if (r1 and r2) else 1)
