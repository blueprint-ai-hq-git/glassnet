#!/usr/bin/env python3
"""eval_dist2_haystack100k.py - 2026-12-31: recall check of shipped checkpoint on the 100k haystack.

STATUS.md gap: long-range recall was NOT re-measured on roll-DIST2-100M/final.pt
(Dec 14-15 suite ran on earlier checkpoints). This probes the persisted 2.9M haystack
(lens/runs/GLASSNET-CTX-EVAL/haystack_ids.npy, 5 needles x 3 depths; 100k haystack via --tokens 100000) with the
DIST2 final.pt, same NEEDLES/direct+paraphrase protocol as eval_ctx.test2.
Read-only eval, no training, no steering. Writes DIST2-RECALL2900K.{json,txt}.
"""
import argparse, json, os, sys, time
import numpy as np
import torch

PROJ = "/run/media/yahya/HARD DISK 4/GlassNet"
sys.path.insert(0, PROJ)
from bpe import BPETokenizer
from glassnet_ctx import GlassNetCtx, GlassNetStream, MAX_CTX

EV = os.path.join(PROJ, "lens/runs/GLASSNET-CTX-EVAL")
NEEDLES = [
    ("zephyr-7", "What was the code name I asked you to remember early on?",
     "Which codename did I tell you to keep track of?"),
    ("marigold bakery", "What bakery name did I mention in passing?",
     "Which bakery did I bring up earlier in our chat?"),
    ("17 camels", "How many camels did I say were in the caravan?",
     "What was the camel count I mentioned?"),
    ("cache_size = 512", "What was the cache_size value in the code we discussed?",
     "In that code snippet, what did cache_size equal?"),
    ("quicksilver orthosis", "What was the name of the prototype device I described?",
     "What did I call that prototype device earlier?"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(PROJ, "lens/runs/roll-DIST2-100M/final.pt"))
    ap.add_argument("--tokens", type=int, default=2900000)  # full 2.9M haystack (CAP), 100k headroom left
    ap.add_argument("--haystack", choices=["2900k", "100k", "32k"], default=None,
                    help="2026-12-31: explicit haystack pick (same 5 needles x 3 depths); overrides --tokens file choice")
    ap.add_argument("--out", default=os.path.join(PROJ, "lens/runs/DIST2-RECALL2900K"))
    a = ap.parse_args()

    tk = BPETokenizer.load(os.path.join(PROJ, "data/chat/tokenizer.json"))
    tag = a.haystack or ("2900k" if a.tokens > 500000 else "100k")
    src, mfile = {"2900k": ("haystack_ids.npy", "haystack-meta.json"),
                  "100k": ("haystack_ids_100k.npy", "haystack-meta_100k.json"),
                  "32k": ("haystack_ids_32k.npy", "haystack-meta_32k.json")}[tag]
    flat = np.load(os.path.join(EV, src))[:a.tokens]
    meta = json.load(open(os.path.join(EV, mfile)))

    ck = torch.load(a.ckpt, map_location="cuda", weights_only=False)
    m = GlassNetCtx(5656, "100M").cuda()
    m.load_state_dict(ck["state_dict"])
    m.eval()

    cap = min(MAX_CTX, a.tokens + 100_000)   # 2026-12-31: pin only what the haystack needs
    # (MAX_CTX = 3M pinned 3.07 GB RAM and, with a second eval running, got OOM-killed rc=137)
    s = GlassNetStream(m, capacity=cap)
    t0 = time.time()
    s.ingest(flat.tolist())
    dt = time.time() - t0
    print("ingest %d tokens in %.1f s (%.0f tok/s) capacity %d n %d"
          % (len(flat), dt, len(flat) / dt, cap, s.n), flush=True)

    rows = []
    for ni, (val, dq, pq) in enumerate(NEEDLES):
        for qtype, q in (("direct", dq), ("paraphrase", pq)):
            ids = tk.encode(q, add_bos=False)
            gen, _, _ = s.answer(ids, max_new=30)
            txt = tk.decode(gen).lower().strip()
            hit = val in txt
            rows.append({"needle": val, "qtype": qtype, "hit": bool(hit), "resp": txt[:120]})
            print("%-20s %-10s hit=%s | %s" % (val, qtype, hit, txt[:100]), flush=True)
    acc = sum(r["hit"] for r in rows) / len(rows)
    res = {"ckpt": a.ckpt, "tokens": int(len(flat)), "capacity": cap,
           "ingest_s": round(dt, 1), "ingest_tok_s": round(len(flat) / dt),
           "recall_acc": round(acc, 3), "hits": sum(r["hit"] for r in rows), "total": len(rows),
           "rows": rows, "needle_depths": meta.get("needles")}
    json.dump(res, open(a.out + ".json", "w"), indent=1)
    with open(a.out + ".txt", "w") as f:
        f.write("DIST2 haystack recall @ %d tokens: %d/%d = %.1f%%\n" %
                (len(flat), res["hits"], res["total"], 100 * acc))
        f.write("ckpt %s | ingest %.0f tok/s (%.1f s)\n" % (a.ckpt, res["ingest_tok_s"], dt))
        for r in rows:
            f.write("  %-20s %-10s hit=%s | %s\n" % (r["needle"], r["qtype"], r["hit"], r["resp"]))
    print("RESULT %d/%d = %.1f%%" % (res["hits"], res["total"], 100 * acc))


if __name__ == "__main__":
    main()
