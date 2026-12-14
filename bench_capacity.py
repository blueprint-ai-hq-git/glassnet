#!/usr/bin/env python3
"""bench_capacity.py - the 3,000,000-token Capacity & Single-Query Latency Benchmark.
Asserts the exact memory law: latent KV = 1,024 bytes/token (512-d fp16) in a CPU-pinned
System-RAM bank + a bounded GPU hot window, i.e. ~2.86 GiB bank at 2.9M tokens.
REAL model latents fill the bank at O(N) cost (local-stack-only writers - the global blocks
are excluded from bank-writing because full global prefill is O(N^2), documented honestly),
then a REAL single query runs over the whole 3M-slot bank with the tiered H2D fetches.
Read-only with respect to training. Results -> lens/runs/BENCH-CAPACITY.json."""
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import glassnet_ctx as G
from glass_layer import DEV, RUNS

N = 3_000_000
GPU_KEEP = G.GlassNetStream.GPU_KEEP
CH = 512


def main():
    torch.manual_seed(3)
    m = G.GlassNetCtx(5656, "10M").to(DEV)
    m.eval()
    t0 = time.time()
    st = G.GlassNetStream(m, capacity=N + 4096, gpu_keep=GPU_KEEP)   # +headroom for the query latents
    ram_bytes = st.lat_ram[:N].numel() * st.lat_ram.element_size()
    gpu_bytes = st.lat.numel() * st.lat.element_size()
    assert ram_bytes == N * 1024, "BANK LAW VIOLATION: %d != %d" % (ram_bytes, N * 1024)
    assert gpu_bytes == GPU_KEEP * 1024, "HOT WINDOW LAW VIOLATION: %d" % gpu_bytes
    print("bank %d tokens x 1024 B = %.2f GiB pinned RAM | GPU hot window %.2f GiB"
          % (N, ram_bytes / 2**30, gpu_bytes / 2**30))
    # fill the bank with REAL latents from the local stack (O(N) total, no global attention)
    rng = np.random.default_rng(11)
    lat_buf = torch.empty(CH, 512, dtype=torch.float16, pin_memory=True)
    for pos in range(0, N, CH):
        x = torch.randint(6, 5000, (1, CH), device=DEV)
        with torch.no_grad():
            h = m.emb(x)
            for li in range(m.n_local):
                h = h + st._run_local(li, h, pos, CH)
            lat = m.w_lat(m.w_lat_norm(h))[0].to(torch.float16)
        st._write_lat(pos, lat)
        if pos and pos % (CH * 200) == 0:
            el = time.time() - t0
            print("  filled %d/%d tok (%.0f tok/s, %.1f min left)" % (pos, N, pos / el, (N - pos) / (pos / el) / 60))
    fill_s = time.time() - t0
    peak_gpu = torch.cuda.max_memory_allocated() / 2**30
    # REAL single query over the FULL 3M-slot bank (tiered H2D fetches per attention chunk)
    q_ids = list(rng.integers(6, 5000, 40))
    lats = []
    for r in range(3):
        torch.cuda.synchronize()
        tq = time.time()
        gen, _, _ = st.answer(q_ids, max_new=16)
        torch.cuda.synchronize()
        lats.append(time.time() - tq)
    res = {
        "bank_tokens": N, "bytes_per_token": 1024, "bank_gib": round(ram_bytes / 2**30, 3),
        "gpu_hot_window_gib": round(gpu_bytes / 2**30, 3), "gpu_keep_tokens": GPU_KEEP,
        "peak_gpu_alloc_gib": round(peak_gpu, 3), "fill_seconds": round(fill_s, 1),
        "fill_tok_per_s": round(N / fill_s),
        "single_query_latency_s": [round(x, 2) for x in lats],
        "query_tokens": 40, "law": "1,024 B/token latent KV; context = System-RAM bound only",
        "honest_limits": ("latents written by the LOCAL stack only (O(N)); full global prefill is "
                          "O(N^2) compute-bound on the 1660S - that ceiling is documented, not hidden"),
    }
    print("fill %.0f tok/s | single-query over 3M slots: %s s | peak GPU %.2f GiB"
          % (N / fill_s, res["single_query_latency_s"], peak_gpu))
    json.dump(res, open(os.path.join(RUNS, "BENCH-CAPACITY.json"), "w"), indent=1)
    del st, m
    torch.cuda.empty_cache()
    print("BENCH DONE")


if __name__ == "__main__":
    main()
