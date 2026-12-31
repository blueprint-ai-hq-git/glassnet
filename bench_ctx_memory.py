#!/usr/bin/env python3
"""bench_ctx_memory.py - 2026-12-31: measure the context memory law of the streaming chat model.

Checks, on CPU (the training GPU stays busy):
  1. latent bank bytes == tokens x 1,024 (512 fp16) EXACTLY, at every milestone
  2. resident memory (RSS) growth vs bank growth
  3. ingest speed and one-question latency at the end of the stream
Usage: python bench_ctx_memory.py <ckpt.pt> [size] [tokens]
"""
import os
import sys
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ["GLASSNET_TOPK"] = "2048"

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from glassnet_ctx import GlassNetCtx, GlassNetStream, LAT_BYTES_PER_TOKEN
from bpe import BPETokenizer


def rss_mb():
    for l in open("/proc/self/status"):
        if l.startswith("VmRSS:"):
            return int(l.split()[1]) / 1024.0
    return 0.0


def main(argv=None):
    argv = sys.argv if argv is None else argv
    ckpt = argv[1]
    size = argv[2] if len(argv) > 2 else "100M"
    ntok = int(argv[3]) if len(argv) > 3 else 4096

    tok = BPETokenizer.load("data/chat/tokenizer.json")
    ids = []
    with open("data/pool10M/pool.jsonl", encoding="utf-8") as f:
        for line in f:
            import json
            ids += tok.encode(json.loads(line)["text"], add_bos=False) + [2]
            if len(ids) >= ntok:
                break
    ids = ids[:ntok]

    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    m = GlassNetCtx(5656, size)
    m.load_state_dict(ck["state_dict"])
    m.eval()
    s = GlassNetStream(m, capacity=ntok + 1000, device="cpu", gpu_keep=min(ntok, 4096))
    print("== ctx memory bench | %s | step %s | %d tokens | LAT_BYTES_PER_TOKEN=%d =="
          % (ckpt, ck.get("step"), ntok, LAT_BYTES_PER_TOKEN), flush=True)

    rss0 = rss_mb()
    t0 = time.time()
    step = max(1, ntok // 4)
    done = 0
    for i in range(0, ntok, step):
        s.ingest(ids[i:i + step])
        done = i + step
        r = s.bytes_report()
        want = done * LAT_BYTES_PER_TOKEN
        ok = (r["latent_bytes"] == want)
        print("  tokens %6d | latent %7.2f MB | B/tok %d | exact %s | total KV %.3f GiB | RSS %.0f MB | %.1f s"
              % (done, r["latent_bytes"] / 1e6, r["latent_bytes_per_token"], ok,
                 r["total_kv_gib"], rss_mb(), time.time() - t0), flush=True)
    el = time.time() - t0
    r = s.bytes_report()
    print("ingested %d tokens in %.1f s (%.0f tok/s), latent %.2f MB, RSS delta %.0f MB (was %.0f)"
          % (ntok, el, ntok / el, r["latent_bytes"] / 1e6, rss_mb() - rss0, rss0))
    print("EXTRAPOLATION 1,000,000 tokens -> %.3f GB RAM; 3,000,000 -> %.3f GB"
          % (1e6 * LAT_BYTES_PER_TOKEN / 1e9, 3e6 * LAT_BYTES_PER_TOKEN / 1e9))

    # one question at the end of the stream
    q = tok.encode("<user> What is 2 + 2?<assistant>", add_bos=False)
    t1 = time.time()
    out = s.answer(q, max_new=16, temperature=0.0)
    dt = time.time() - t1
    gen = out[0] if isinstance(out, (tuple, list)) else out
    try:
        text = tok.decode(gen)
    except Exception:
        text = str(gen)
    print("answer after the stream: %r  (%.2f s)" % (str(text)[:80].replace("\n", " "), dt), flush=True)

    exact = (r["latent_bytes"] == ntok * LAT_BYTES_PER_TOKEN)
    print("VERDICT: bytes-per-token law exact=%s | %.0f tok/s ingest | one question %.2f s after %d tokens"
          % (exact, ntok / el, dt, ntok))


if __name__ == "__main__":
    main()
