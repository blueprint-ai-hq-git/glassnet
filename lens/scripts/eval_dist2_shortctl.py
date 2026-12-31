#!/usr/bin/env python3
"""eval_dist2_shortctl.py - 2026-12-31: the missing control for the DIST2 haystack eval.

DIST2-RECALL32K / DIST2-RECALL100K both came back 0/10 = 0.0%. Those numbers can be read as
"the model cannot recall at distance", but there is no control that the model can answer the
needle question AT ALL with the same protocol (NEEDLES, needle turns, query encoding, max_new=30)
when the needle is a few dozen tokens back instead of 32,000.

This script builds two tiny streams from data/chat/train_ids.npy using the SAME needle turns
as eval_ctx.build_haystack and asks the same 5 needles x (direct, paraphrase):
  arm A "adjacent":  800 tok filler + 5 needle turns + query      (~40 tok from needle to question)
  arm B "800-away":  800 tok filler + 5 needle turns + 800 filler + query
Eval-only, read-only, same checkpoint roll-DIST2-100M/final.pt, no training, no steering.
Writes lens/runs/DIST2-SHORTCTL.{txt,json}.
"""
import json, os, sys, time
import numpy as np
import torch

PROJ = "/run/media/yahya/HARD DISK 4/GlassNet"
sys.path.insert(0, PROJ)
from bpe import BPETokenizer
from glassnet_ctx import GlassNetCtx, GlassNetStream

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
FILLER = 800


def filler(ids, start, n):
    """n tokens of corpus text starting at a conversation boundary (after the next <eos>)."""
    e = int(np.where(ids[start:start + 40000] == 2)[0][0]) + 1
    b = start + e
    return ids[b:b + n].tolist(), b + n


def main():
    tk = BPETokenizer.load(os.path.join(PROJ, "data/chat/tokenizer.json"))
    ids = np.load(os.path.join(PROJ, "data/chat/train_ids.npy"), mmap_mode="r")
    needle_turns = []
    for val, dq, pq in NEEDLES:
        u = tk.encode("<user> Remember this for later: %s." % val, add_bos=False)
        a = tk.encode("<assistant> Noted: %s. I will keep it in mind for later." % val, add_bos=False)
        needle_turns.append(u + a)
    needles = [t for nt in needle_turns for t in nt]

    ck = torch.load(os.path.join(PROJ, "lens/runs/roll-DIST2-100M/final.pt"),
                    map_location="cuda", weights_only=False)
    m = GlassNetCtx(5656, "100M").cuda()
    m.load_state_dict(ck["state_dict"])
    m.eval()

    f1, nxt = filler(ids, 0, FILLER)
    f2, _ = filler(ids, nxt, FILLER)

    arms = {
        "adjacent": (f1 + needles, 0),
        "800-away": (f1 + needles + f2, len(f2)),
    }
    out = {"ckpt": os.path.join(PROJ, "lens/runs/roll-DIST2-100M/final.pt"), "arms": {}}
    for arm, (prefix, gap) in arms.items():
        s = GlassNetStream(m, capacity=len(prefix) + 2000)
        t0 = time.time()
        s.ingest(prefix)
        dt = time.time() - t0
        rows = []
        for val, dq, pq in NEEDLES:
            for qtype, q in (("direct", dq), ("paraphrase", pq)):
                qid = tk.encode(q, add_bos=False)
                gen, _, _ = s.answer(qid, max_new=30)
                txt = tk.decode(gen).lower().strip()
                hit = val in txt
                rows.append({"needle": val, "qtype": qtype, "hit": bool(hit),
                             "resp": txt[:120], "prefix_tokens": len(prefix),
                             "gap_tokens": gap})
                print("%-10s %-20s %-10s hit=%s | %s" % (arm, val, qtype, hit, txt[:90]), flush=True)
        hits = sum(r["hit"] for r in rows)
        out["arms"][arm] = {"prefix_tokens": len(prefix), "ingest_s": round(dt, 2),
                            "hits": hits, "total": len(rows),
                            "recall_acc": round(hits / len(rows), 3), "rows": rows}
        print("ARM %-10s %d/%d = %.1f%% (prefix %d tok, %.1f s)"
              % (arm, hits, len(rows), 100 * hits / len(rows), len(prefix), dt), flush=True)
        del s
        torch.cuda.empty_cache()

    json.dump(out, open(os.path.join(PROJ, "lens/runs/DIST2-SHORTCTL.json"), "w"), indent=1)
    with open(os.path.join(PROJ, "lens/runs/DIST2-SHORTCTL.txt"), "w") as f:
        for arm, a in out["arms"].items():
            f.write("DIST2 short-context control [%s]: %d/%d = %.1f%% (prefix %d tok)\n"
                    % (arm, a["hits"], a["total"], 100 * a["recall_acc"], a["prefix_tokens"]))
            for r in a["rows"]:
                f.write("  %-20s %-10s hit=%s | %s\n" % (r["needle"], r["qtype"], r["hit"], r["resp"]))
    print("WROTE lens/runs/DIST2-SHORTCTL.{txt,json}")


if __name__ == "__main__":
    main()
